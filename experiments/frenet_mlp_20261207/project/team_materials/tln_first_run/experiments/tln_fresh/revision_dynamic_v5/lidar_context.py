"""Local scan features for sensor-conditioned control distillation."""
import numpy as np


def lidar_sectors(scan):
    """Return 36 sector minima in metres from the 1080 calibrated beams."""
    scan = np.asarray(scan, dtype=np.float32)
    if scan.shape != (1080,):
        raise ValueError(f'Expected 1080 LiDAR ranges, got {scan.shape}')
    valid = np.isfinite(scan) & (scan > .05)
    return np.where(valid, np.minimum(scan,8.), 8.).reshape(36,30).min(axis=1)
