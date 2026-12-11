"""Expand the hybrid policy's teacher coverage on archived one/three-obstacle runs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent
ARCHIVE = SHARED / 'frenet_prebrake_supervision_20261206'
PARENT = SHARED / 'frenet_hybrid_motion_20261206/model'
ACTIVE = SHARED / 'frenet_box_visibility_holdout_20261206'
COLLECTION = SHARED / 'frenet_matched_pass_20261206'
EXTRACTOR = SHARED / 'frenet_mlp_dataset_ZbUbuo/extract.py'
sys.path.insert(0, str(COLLECTION))
from collect_motion_state_targets import collect


def read(path):
    return json.loads(path.read_text())


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    original = read(PARENT / 'metrics.json')
    panel = read(ACTIVE / 'run_manifest.json')
    previous = read(COLLECTION / 'motion_targets/manifest.json')
    assert hash_file(COLLECTION / 'motion_targets/manifest.json') == original['data_manifest_sha256']
    assert panel['weights_sha256'] == original['weights_sha256']
    all_runs = read(ARCHIVE / 'verified_closed_loop.json')
    assert all_runs['complete']
    records = []
    for seed, obstacles in ((601462, 1), (601462, 3), (601464, 1), (601464, 3)):
        assert seed in original['train_seeds'] and seed not in original['val_seeds']
        assert seed not in set(original['reserved']) | set(panel['reserved_seeds'])
        assert not any((r['seed'], r['obstacles']) == (seed, obstacles) for r in previous)
        [pair] = [r for r in all_runs['comparisons'] if (r['seed'], r['obstacles']) == (seed, obstacles)]
        [entry] = [r for r in all_runs['runs'] if (r['seed'], r['obstacles'], r['arm']) ==
                   (seed, obstacles, 'teacher')]
        assert pair['strict'] and entry['valid'] and not entry['underfill'] and not entry['collisions']
        source = Path(entry['run'])
        directory = ROOT / f'{seed}_obs{obstacles}'
        directory.mkdir(exist_ok=True)
        if not (directory / 'summary.json').exists():
            with (directory / 'replay.log').open('w') as log:
                subprocess.run([sys.executable, str(EXTRACTOR), str(source), str(directory)],
                               check=True, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, NUMBA_CACHE_DIR=str(ROOT / 'cache')))
        replay = read(directory / 'summary.json')
        meta = read(source / 'run_info.json')
        assert replay['seed'] == meta['seed'] == seed
        assert replay['requested_obstacles'] == meta['num_obstacles'] == obstacles
        assert replay['limited'] is None and replay['bundle_sha256'] == meta['bundle_sha256']
        labels = directory / 'samples.npz'
        joined = collect(source, labels, 'sensor_pair_stamp_ns')
        assert len(joined['x']) == replay['counts']['included'] > 0
        assert np.isfinite(joined['x']).all() and np.isfinite(joined['target']).all()
        shard = directory / 'motion.npz'
        np.savez_compressed(shard, **joined)
        record = dict(seed=seed, obstacles=obstacles, split='train', rows=len(joined['x']),
                      source=str(source), source_sha256=hash_file(source / 'live.jsonl'),
                      bundle_sha256=meta['bundle_sha256'], samples_sha256=hash_file(labels),
                      data_path=str(shard), data_sha256=hash_file(shard), replay=replay['counts'])
        records.append(record)
        print(seed, obstacles, record['rows'], replay['counts'], flush=True)
        (ROOT / 'manifest.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
