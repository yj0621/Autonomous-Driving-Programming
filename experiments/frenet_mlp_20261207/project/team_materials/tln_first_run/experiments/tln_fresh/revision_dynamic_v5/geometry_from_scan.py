"""Estimate an object's square footprint from accumulated LiDAR surfaces.

The radius is a fitted variable, never the simulator's obstacle-size constant.
Partial views remain uncertain; callers add their own safety padding.
"""
import numpy as np
from scipy.optimize import least_squares


def fit_square(points, prior, theta, prior_radius=None):
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    prior = np.asarray(prior, dtype=float)
    if len(points) < 4:
        radius = 0.2 if prior_radius is None else float(prior_radius)
        return prior, float(theta), radius
    # A single wall return or a point from a neighbouring cluster must not set
    # the fitted size.  Keep the dense 95% core, then use coordinate quantiles
    # rather than the absolute min/max extent.
    median = np.median(points, axis=0)
    distance = np.linalg.norm(points - median, axis=1)
    cutoff = np.quantile(distance, .95)
    core = points[distance <= cutoff]
    if len(core) >= 4:
        points = core
    # Measure extent in the cluster's principal frame so an angled face does
    # not look larger merely because its x/y bounding box is diagonal.
    centred = points - np.median(points, axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    local = centred @ axes.T
    low, high = np.quantile(local, [.05, .95], axis=0)
    observed = float(np.clip(np.max(high - low) / 2, 0.06, 0.6))
    # A partial square surface supports a modest unobserved depth, not an
    # arbitrarily larger square.  Keep the bound tied to measured geometry.
    radius_upper = float(min(.7, max(.12, 1.25 * observed + .03)))
    radius_start = observed if prior_radius is None else float(np.clip(prior_radius, .04, radius_upper))
    best = None
    for angle in (theta, theta - 0.45, theta + 0.45):
        def residual(z):
            co, si = np.cos(z[2]), np.sin(z[2])
            q = (points - z[:2]) @ np.array([[co, -si], [si, co]])
            surface = np.max(np.abs(q), axis=1) - z[3]
            terms = [surface, 0.12 * (z[:2] - prior), [0.6 * (z[3] - observed)]]
            if prior_radius is not None:
                terms.append([0.8 * (z[3] - float(prior_radius))])
            return np.concatenate(terms)
        fit = least_squares(
            residual, np.r_[prior, angle, radius_start],
            bounds=(np.r_[prior - 0.65, theta - 1.3, 0.04],
                    np.r_[prior + 0.65, theta + 1.3, radius_upper]),
            loss='soft_l1', f_scale=0.02, max_nfev=40,
        )
        score = float(np.mean(np.minimum(residual(fit.x)[:len(points)]**2, 0.02)))
        if best is None or score < best[0]:
            best = score, fit.x
    fitted = best[1]
    return fitted[:2], float(fitted[2]), float(fitted[3])


def _box_ray_evidence(scan, origin, headings, center, theta, radius):
    """Count observed rays reaching the front face or crossing the whole square."""
    co, si = np.cos(theta), np.sin(theta)
    local_origin = (origin - center) @ np.array([[co, -si], [si, co]])
    local_angles = headings - theta
    direction = np.column_stack((np.cos(local_angles), np.sin(local_angles)))
    parallel = np.abs(direction) < 1e-12
    denominator = np.where(parallel, 1., direction)
    face_a = (-radius - local_origin) / denominator
    face_b = (radius - local_origin) / denominator
    entry = np.where(parallel, -np.inf, np.minimum(face_a, face_b)).max(axis=1)
    exit_ = np.where(parallel, np.inf, np.maximum(face_a, face_b)).min(axis=1)
    misses = np.any(parallel & (np.abs(local_origin) > radius), axis=1)
    measured = (~misses & (entry >= .05) & (entry < 7.) & (exit_ >= entry + .04)
                & np.isfinite(scan) & (scan > .05) & (scan < 8.5))
    surface = np.count_nonzero(measured & (np.abs(scan - entry) <= .05))
    through = np.count_nonzero(measured & (scan > exit_ + .05))
    return surface, through


def origin_inside_free_rays(scan, origin, headings, center, theta, radius):
    """Reject a solid fit enclosing the scanner when rays see through it."""
    co, si = np.cos(theta), np.sin(theta)
    local_origin = (origin - center) @ np.array([[co, -si], [si, co]])
    if np.max(np.abs(local_origin)) >= radius - .025:
        return False
    angles = headings - theta
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    with np.errstate(divide='ignore', invalid='ignore'):
        faces = np.maximum((radius - local_origin) / directions,
                           (-radius - local_origin) / directions)
    exits = faces.min(axis=1)
    through = np.isfinite(scan) & (scan > .05) & (scan < 8.5) & (scan > exits + .05)
    # Require support in several angular regions, rather than treating a
    # sparse corridor of invalid beams as evidence of an empty footprint.
    return sum(np.count_nonzero(quarter) >= 5 for quarter in np.array_split(through,4)) >= 3


def refit_supported(scan, origin, headings, candidate, previous):
    """Keep a previously observed face when the latest scan contradicts a refit."""
    if origin_inside_free_rays(scan, origin, headings, *candidate):
        return False
    candidate_surface, candidate_through = _box_ray_evidence(scan, origin, headings, *candidate)
    if candidate_surface or candidate_through < 5:
        return True
    previous_surface, _ = _box_ray_evidence(scan, origin, headings, *previous)
    return previous_surface < 3
