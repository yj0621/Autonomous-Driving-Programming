"""Single-shard cache keeps memory bounded by one run per loader worker."""
import bisect
import json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset


class ShardDataset(Dataset):
    def __init__(self, root, split, preload=False, trajectory=False):
        self.fields=('scan','features','actions','critical') + (('trajectory',) if trajectory else ())
        self.root = Path(root)
        manifest = json.loads((self.root/'manifest.json').read_text())
        if not manifest.get('complete'):
            raise ValueError('Dataset build incomplete; inspect manifest rejections')
        self.shards = [s for s in manifest['shards'] if s['split'] == split and s['samples']]
        self.ends = np.cumsum([s['samples'] for s in self.shards]).tolist()
        if not self.ends:
            raise ValueError(f'Empty split: {split}')
        self.cached_index = None
        self.cached = None
        self.preloaded = None
        if preload:
            arrays = []
            for shard in self.shards:
                with np.load(self.root/shard['file'], allow_pickle=False) as z:
                    values = {k: z[k] for k in self.fields}
                    values['urgent'] = z['urgent'] if 'urgent' in z.files else np.zeros(shard['samples'], dtype=bool)
                    values['dagger'] = np.full(shard['samples'], shard.get('kind') == 'dagger', dtype=bool)
                    arrays.append(values)
            self.preloaded = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.preloaded is not None:
            return {k: v[index] for k, v in self.preloaded.items()}
        shard = bisect.bisect_right(self.ends, index)
        if self.cached_index != shard:
            with np.load(self.root/self.shards[shard]['file'], allow_pickle=False) as z:
                self.cached = {k: z[k] for k in self.fields}
                self.cached['urgent'] = z['urgent'] if 'urgent' in z.files else np.zeros(len(self.cached['critical']), dtype=bool)
            self.cached_index = shard
        local = index-(self.ends[shard-1] if shard else 0)
        result = {k: v[local] for k, v in self.cached.items()}
        result['dagger'] = self.shards[shard].get('kind') == 'dagger'
        return result


class ShardBatchSampler:
    """Shuffle within runs and run order, without repeatedly reloading shards."""
    def __init__(self, dataset, batch_size, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return sum(((s['samples']+self.batch_size-1)//self.batch_size)*s.get('epoch_repeats',1) for s in self.dataset.shards)

    def __iter__(self):
        rng = np.random.default_rng(self.seed+self.epoch)
        self.epoch += 1
        shards = [i for i,s in enumerate(self.dataset.shards) for _ in range(s.get('epoch_repeats',1))]
        for shard in rng.permutation(shards):
            start = self.dataset.ends[shard-1] if shard else 0
            indices = rng.permutation(self.dataset.ends[shard]-start)+start
            for i in range(0, len(indices), self.batch_size):
                yield indices[i:i+self.batch_size].tolist()


class WeightedShardBatchSampler:
    """Allocate epoch draws globally by weight, then sample within each cached run.

    A homogeneous critical run receives more draws; its importance cannot cancel
    through batch-local loss normalization. Training must not apply weights twice.
    """
    def __init__(self, dataset, batch_size, seed=42, critical_weight=3., urgent_weight=4., slow_weight=8., mix_batches=False):
        if batch_size < 1 or any(not np.isfinite(x) or x < 1 for x in (critical_weight, urgent_weight, slow_weight)):
            raise ValueError('Positive batch size and finite weights >= 1 required')
        self.dataset, self.batch_size, self.seed, self.epoch = dataset, batch_size, seed, 0
        self.mix_batches = mix_batches
        self.probabilities = []
        masses = []
        urgent_mass = dagger_mass = critical_mass = 0.
        for shard in dataset.shards:
            with np.load(dataset.root/shard['file'], allow_pickle=False) as z:
                critical = z['critical'].astype(bool)
                urgent = z['urgent'].astype(bool) if 'urgent' in z.files else np.zeros(len(critical), dtype=bool)
                slow = z['features'][:, 0] < .3/3.8
            weights = np.where(critical, critical_weight, 1.) * np.where(urgent, urgent_weight, 1.) * np.where(slow, slow_weight, 1.)
            weights *= shard.get('epoch_repeats', 1)
            if len(weights) != shard['samples'] or not np.isfinite(weights).all() or weights.sum() <= 0:
                raise ValueError('Invalid shard sampling weights')
            masses.append(weights.sum())
            urgent_mass += weights[urgent].sum()
            critical_mass += weights[critical].sum()
            dagger_mass += weights.sum() if shard.get('kind') == 'dagger' else 0.
            self.probabilities.append(weights/weights.sum())
        total_draws = sum(s['samples']*s.get('epoch_repeats', 1) for s in dataset.shards)
        masses = np.asarray(masses)
        ideal = total_draws*masses/masses.sum()
        self.counts = np.floor(ideal).astype(int)
        remaining = total_draws-int(self.counts.sum())
        self.counts[np.argsort(-(ideal-self.counts), kind='stable')[:remaining]] += 1
        self.statistics = dict(total_draws=total_draws, mix_batches=mix_batches, expected_urgent_fraction=float(urgent_mass/masses.sum()),
                               expected_critical_fraction=float(critical_mass/masses.sum()),
                               expected_dagger_fraction=float(dagger_mass/masses.sum()), shard_draws=self.counts.tolist())

    def __len__(self):
        if self.mix_batches:
            return (self.statistics['total_draws']+self.batch_size-1)//self.batch_size
        return int(sum((n+self.batch_size-1)//self.batch_size for n in self.counts))

    def __iter__(self):
        rng = np.random.default_rng(self.seed+self.epoch)
        self.epoch += 1
        mixed = []
        for shard in rng.permutation(len(self.dataset.shards)):
            start = self.dataset.ends[shard-1] if shard else 0
            indices = rng.choice(self.dataset.shards[shard]['samples'], size=self.counts[shard],
                                 replace=True, p=self.probabilities[shard])+start
            if self.mix_batches:
                mixed.append(indices)
                continue
            for i in range(0, len(indices), self.batch_size):
                yield indices[i:i+self.batch_size].tolist()
        if self.mix_batches:
            indices = rng.permutation(np.concatenate(mixed))
            for i in range(0, len(indices), self.batch_size):
                yield indices[i:i+self.batch_size].tolist()
