"""Explicit-device BC training with validation and self-contained checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .dataset import ShardDataset, ShardBatchSampler
from .model import ChunkBC
from .schema import LOW, HIGH, DT, HORIZON


def device_for(name):
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
    return torch.device(name)


def train(data, output, epochs=20, batch_size=128, lr=1e-4, device='cpu', seed=42, first_action_weight=1., slow_weight=1.):
    if epochs < 1 or batch_size < 1 or lr <= 0 or first_action_weight < 1 or slow_weight < 1:
        raise ValueError('epochs, batch_size and lr must be positive')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)
    dev = device_for(device)
    model = ChunkBC().to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    train_data = ShardDataset(data, 'train')
    loaders = {'train': DataLoader(train_data,
                batch_sampler=ShardBatchSampler(train_data, batch_size, seed), num_workers=0),
               'validation': DataLoader(ShardDataset(data, 'validation'),
                                        batch_size=batch_size, num_workers=0)}
    # Critical weighting is a loss weight, not oversampling.
    manifest_bytes = (Path(data)/'manifest.json').read_bytes()
    config = dict(schema_version=1, architecture='chunk_bc_v1', action_dt_s=DT,
                  history_mode=json.loads(manifest_bytes).get('history_mode', 'strict'),
                  horizon=HORIZON, action_low=LOW.tolist(), action_high=HIGH.tolist(),
                  seed=seed, batch_size=batch_size, lr=lr, device=str(dev),
                  smoke_only=json.loads(manifest_bytes).get('smoke_only', False),
                  first_action_weight=first_action_weight, slow_weight=slow_weight,
                  selection_metric='validation_objective', critical_loss_weight=2., dataset_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  parameters=sum(p.numel() for p in model.parameters()),
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                  parameter_device=str(next(model.parameters()).device),
                  device_name=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu')
    best = float('inf'); history = []
    for epoch in range(epochs):
        start = time.perf_counter(); metrics = {}
        for split, loader in loaders.items():
            model.train(split == 'train'); total = count = objective_total = first_total = 0
            for batch in loader:
                x, f, y = [batch[k].to(dev) for k in ('scan', 'features', 'actions')]
                with torch.set_grad_enabled(split == 'train'):
                    errors = (model(x, f)-y).square().mean(dim=2)
                    loss_per = errors.mean(dim=1)
                    objective = (errors.sum(dim=1)+(first_action_weight-1)*errors[:, 0])/(HORIZON+first_action_weight-1)
                    if split == 'train':
                        weights = 1+batch['critical'].to(dev).float()
                        weights = weights*torch.where(f[:, 0] < .3/3.8, slow_weight, 1.)
                        loss = (objective*weights).sum()/weights.sum()
                        optimizer.zero_grad(); loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                total += loss_per.detach().sum().item(); count += len(y)
                objective_total += objective.detach().sum().item()
                first_total += errors[:, 0].detach().sum().item()
            metrics[split+'_mse'] = total/count
            metrics[split+'_objective'] = objective_total/count
            metrics[split+'_first_mse'] = first_total/count
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
            metrics['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(dev)
        metrics.update(epoch=epoch+1, seconds=time.perf_counter()-start)
        history.append(metrics); print(json.dumps(metrics), flush=True)
        if metrics['validation_objective'] < best:
            best = metrics['validation_objective']
            torch.save({'config': config, 'state_dict': model.state_dict(),
                        'epoch': epoch+1, 'validation_mse': metrics['validation_mse'],
                        'validation_objective': best, 'validation_first_mse': metrics['validation_first_mse']}, output/'best.pt')
        (output/'metrics.json').write_text(json.dumps({'config': config, 'history': history}, indent=2)+'\n')
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=20); p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--first-action-weight', type=float, default=1.)
    p.add_argument('--slow-weight', type=float, default=1.)
    p.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    train(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
