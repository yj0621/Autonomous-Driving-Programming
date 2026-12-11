"""LiDAR likelihood-field registration; no simulator or ROS state dependency."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.optimize import least_squares


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class LikelihoodField:
    def __init__(self, free, resolution, origin):
        self.resolution = float(resolution)
        self.origin = np.asarray(origin[:2], dtype=float)
        self.origin_yaw = float(origin[2])
        # A signed surface field has a gradient on BOTH sides of a wall.
        # An unsigned free-space EDT incorrectly rewards points deep inside
        # occupied cells with zero residual and can accept an impossible pose.
        self.distance = gaussian_filter(
            (distance_transform_edt(free) - distance_transform_edt(~free))
            * self.resolution, sigma=0.6
        )

    def residuals(self, pose, points):
        co, si = np.cos(pose[2]), np.sin(pose[2])
        world = points @ np.array([[co, si], [-si, co]]) + pose[:2]
        delta = world - self.origin
        co, si = np.cos(self.origin_yaw), np.sin(self.origin_yaw)
        local = delta @ np.array([[co, -si], [si, co]])
        cols = local[:, 0] / self.resolution
        rows = self.distance.shape[0] - 1 - local[:, 1] / self.resolution
        return map_coordinates(self.distance, [rows, cols], order=1,
                               mode='constant', cval=2.0)

    def register(self, prediction, points):
        prediction = np.asarray(prediction, dtype=float)
        if len(points) < 35 or not np.isfinite(points).all():
            return prediction, {'accepted': False, 'reason': 'insufficient_scan'}
        # Foreground obstacles are outliers against the static map. Restrict to
        # returns near a mapped surface and retain a robust loss for the rest.
        near = np.abs(self.residuals(prediction, points)) < 0.7
        selected = points[near]
        if len(selected) < 35:
            return prediction, {'accepted': False, 'reason': 'map_mismatch'}

        def objective(candidate):
            prior = (candidate - prediction) * [0.12, 0.12, 0.25]
            return np.r_[self.residuals(candidate, selected), prior]

        fit = least_squares(
            objective, prediction, bounds=(prediction - [0.65, 0.65, 0.25],
                                          prediction + [0.65, 0.65, 0.25]),
            loss='soft_l1', f_scale=0.06, max_nfev=18,
        )
        residual = np.abs(self.residuals(fit.x, points))
        fraction = float(np.mean(residual < 0.18))
        median = float(np.median(residual))
        body_clearance = float(self.residuals(fit.x, np.zeros((1, 2)))[0])
        innovation = fit.x - prediction
        # Localization determines whether a pose is map-consistent, not whether
        # the full vehicle can move safely. A valid pose may be near a wall.
        # The signed field must place its center in free space; the controller's
        # independent footprint/braking checks retain their original margins.
        scan_fit_valid = bool(np.isfinite(fit.x).all() and fraction >= 0.55
                              and median < 0.16)
        center_free = bool(body_clearance > 0.0)
        accepted = scan_fit_valid and center_free
        return fit.x, {'accepted': accepted, 'scan_fit_valid': scan_fit_valid,
                       'center_free': center_free, 'inlier_fraction': fraction,
                       'median_map_distance_m': median, 'points': len(points),
                       'body_clearance_m': body_clearance,
                       'innovation_xy_m': float(np.linalg.norm(innovation[:2])),
                       'innovation_yaw_rad': float(innovation[2])}
