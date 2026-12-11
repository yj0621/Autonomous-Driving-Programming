"""Compare coverage expansion against the same number of standard updates."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from numba import njit


ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent
sys.path.insert(0, str(SHARED / 'frenet_approach_steering_dev_20261206'))
from train import ACTIVE_PANEL, PARENT, STATE_COLUMNS, TARGETS, collect, digest, reflect

MODULE, = (ACTIVE_PANEL.parent / 'project').glob(
    'team_materials/*/experiments/tln_fresh/revision_dynamic_v5')
sys.path.insert(0, str(MODULE))
from motion_decoder import decode_forecast


@njit(cache=True)
def decode_first(features, initial, prediction, params):
    command = np.empty((len(initial), 2))
    for i in range(len(initial)):
        command[i] = decode_forecast(initial[i], features[i, 103], prediction[i, :1], params)[0]
    return command


def read(path):
    return json.loads(path.read_text())


def metrics(predicted, features, states, labels, params, condition):
    actions = decode_first(features, states, predicted, params)
    subsets = {'all': np.ones(len(features), dtype=bool),
               'moving_below_0_75_mps': (states[:, 3] < .75) & (labels[:, 1] > .25)}
    subsets.update({f'obs{n}': condition == n for n in (1, 3, 5)})
    result = {}
    for name, mask in subsets.items():
        residual = actions[mask] - labels[mask]
        result[name] = dict(rows=len(residual), mae=np.abs(residual).mean(0).tolist(),
                            mean_signed=residual.mean(0).tolist(),
                            p95_absolute=np.quantile(np.abs(residual), .95, axis=0).tolist(),
                            predicts_stop=int((actions[mask, 1] <= .05).sum()),
                            teacher_stops=int((labels[mask, 1] <= .05).sum()))
    return result


def training_arrays(x, y, norms):
    mx, my = reflect(x, y)
    raw_x, raw_y = np.r_[x, mx], np.r_[y, my]
    x_norm = (raw_x - norms['x_mean']) / norms['x_std']
    y_norm = (raw_y - norms['y_mean']) / norms['y_std']
    return torch.from_numpy(x_norm), torch.from_numpy(y_norm.reshape(-1, 24))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old = read(TARGETS / 'manifest.json')
    extra = read(ROOT / 'manifest.json')
    prior = read(PARENT / 'metrics.json')
    active = read(ACTIVE_PANEL)
    assert digest(PARENT / 'weights.npz') == prior['weights_sha256'] == active['weights_sha256']
    assert digest(TARGETS / 'manifest.json') == prior['data_manifest_sha256']
    train_seeds, val_seeds = ({r['seed'] for r in old if r['split'] == split}
                             for split in ('train', 'val'))
    assert train_seeds == set(prior['train_seeds']) and val_seeds == set(prior['val_seeds'])
    assert not train_seeds & val_seeds
    assert not (set(active['reserved_seeds']) | set(prior['reserved'])) & (train_seeds | val_seeds)
    assert {(r['seed'], r['obstacles']) for r in extra} == {
        (601462, 1), (601462, 3), (601464, 1), (601464, 3)}
    assert not {(r['seed'], r['obstacles']) for r in extra} & {(r['seed'], r['obstacles']) for r in old}
    assert all(r['seed'] in train_seeds and r['split'] == 'train' for r in extra)
    samples = collect(('train', 'val'), old)

    new_features, new_target = [], []
    for row in extra:
        path = Path(row['data_path'])
        assert path.is_relative_to(ROOT) and digest(path) == row['data_sha256']
        with np.load(path, allow_pickle=False) as part:
            target = part['target'].copy()
            target[:, :, 2] = part['expert'][:, :, 0]
            new_target.append(target)
            new_features.append(np.c_[part['x'], part['initial'][:, STATE_COLUMNS]].astype(np.float32))

    val_features, _, val_expert = samples['val']
    states, condition = [], []
    for row in old:
        if row['split'] != 'val':
            continue
        with np.load(TARGETS / f"{row['kind']}_{row['seed']}_obs{row['obstacles']}.npz",
                     allow_pickle=False) as part:
            states.append(part['initial'])
            condition.extend([row['obstacles']] * len(part['x']))
    states, condition = np.concatenate(states), np.asarray(condition)
    np.testing.assert_array_equal(states[:, STATE_COLUMNS].astype(np.float32), val_features[:, 141:])

    import yaml
    cfg = yaml.safe_load((MODULE.parents[2] / 'sim_params.yaml').read_text())
    fields = ('mu', 'C_Sf', 'C_Sr', 'lf', 'lr', 'h', 'm', 'I', 's_min', 's_max',
              'sv_min', 'sv_max', 'v_switch', 'a_max', 'v_min', 'v_max')
    params = np.array([cfg[n] for n in fields], float)
    with np.load(PARENT / 'weights.npz', allow_pickle=False) as f:
        frozen = dict(f)
    norms = {name: frozen[name] for name in ('x_mean', 'x_std', 'y_mean', 'y_std')}
    base_x, base_y = training_arrays(*samples['train'][:2], norms)
    extra_x, extra_y = training_arrays(np.concatenate(new_features), np.concatenate(new_target), norms)
    batch_x = (base_x, extra_x)
    batch_y = (base_y, extra_y)
    val_x = torch.from_numpy((val_features - norms['x_mean']) / norms['x_std'])
    model = nn.Sequential(nn.Linear(base_x.shape[1], frozen['0.weight'].shape[0]), nn.ReLU(),
                          nn.Linear(frozen['2.weight'].shape[1], frozen['2.weight'].shape[0]),
                          nn.ReLU(), nn.Linear(frozen['4.weight'].shape[1], 24))
    initial = {name: torch.from_numpy(frozen[name].copy()) for name in model.state_dict()}
    model.load_state_dict(initial)

    def validate():
        with torch.inference_mode():
            pred = model(val_x).numpy().reshape(-1, 8, 3) * norms['y_std'] + norms['y_mean']
        return metrics(pred, val_features, states, val_expert[:, 0], params, condition)

    report = dict(parent_sha256=digest(PARENT / 'weights.npz'),
                  original_training_rows=len(base_x) // 2, new_training_rows=len(extra_x) // 2,
                  train_seeds=sorted(train_seeds), val_seeds=sorted(val_seeds),
                  frozen_panel_results_used=False, decoded_channel_order=['steering_rad', 'target_speed_mps'],
                  baseline=validate(), candidates={})
    importance = (torch.tensor([2., 1.5, 1.2, 1., .9, .75, .65, .55])[:, None] *
                  torch.tensor([.35, 1., 1.6])[None, :]).reshape(1, -1)
    epochs = 6
    batches = 124
    for name, extra_sample_source in [('continuation', 0), ('expanded', 1)]:
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00012, weight_decay=.0001)
        indices = torch.Generator().manual_seed(112)
        added = torch.Generator().manual_seed(207)
        for epoch in range(epochs):
            for _ in range(batches):
                base_ids = torch.randint(len(base_x), (144,), generator=indices)
                other_ids = torch.randint(len(batch_x[extra_sample_source]), (48,), generator=added)
                features = torch.cat((base_x[base_ids], batch_x[extra_sample_source][other_ids]))
                targets = torch.cat((base_y[base_ids], batch_y[extra_sample_source][other_ids]))
                errors = torch.nn.functional.smooth_l1_loss(model(features), targets, reduction='none')
                optimizer.zero_grad(set_to_none=True)
                (errors * importance).mean().backward()
                optimizer.step()
        scores = validate()
        out = ROOT / f'{name}.npz'
        np.savez(out, **norms, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        report['candidates'][name] = dict(weights_sha256=digest(out), metrics=scores)
        print(name, scores, flush=True)
    report.update(epochs=epochs, batches_per_epoch=batches, added_batch_fraction=.25)
    (ROOT / 'offline_comparison.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
