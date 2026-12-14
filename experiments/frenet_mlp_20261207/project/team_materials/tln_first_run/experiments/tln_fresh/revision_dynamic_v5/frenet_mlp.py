"""CPU-only Frenet path tracking by a distilled MPCC policy."""
from pathlib import Path

import numpy as np
from numba import njit
from collision_geometry import footprint_gaps

from sampled_mpcc import SampledMPCC, perceived_geometry, reference_safe
from command_projection import project_sequence
from launch_decode import resume_prefix
from lidar_context import lidar_sectors
from motion_decoder import decode_forecast

DISTANCES = np.linspace(0.0, 8.4, 20)
BRAKING_OBSTACLE_MARGIN = 0.025


@njit(cache=True)
def connector_obstacle_clearance(ref, body, sdf, origin, resolution, geometry):
    margin = 3.0
    for i in range(len(body)):
        pose = np.array([ref[i, 0], ref[i, 1], 0.0, 0.0, body[i], 0.0, 0.0])
        _, obstacle = footprint_gaps(pose, sdf, origin, resolution, geometry)
        margin = min(margin, obstacle)
    return margin


class FrenetMLP:
    def __init__(self, world):
        self.planner = SampledMPCC(world, minimum_cached_preview_m=float(DISTANCES[-1]))
        self.params = self.planner.params
        with np.load(Path(__file__).with_name('frenet_mlp_weights.npz')) as file:
            self.weights = dict(file)
        self.stopped_updates = 0
        self.stationary_since_ns = None
        self.last_sample_ns = None
        self.last_connector_attempt = None

    def act(self, planned, state, obstacles, hint, previous, scan, geometry=None):
        world = self.planner.w
        progress = world.project(*planned[:2], hint=hint)
        for _ in range(3):
            tangent = world.path(progress % world.length, 1)
            correction = np.dot(planned[:2] - world.xy(progress), tangent)
            progress += float(np.clip(correction / max(np.dot(tangent, tangent), .1), -.2, .2))
        self.stopped_updates = (
            self.stopped_updates + 1 if abs(planned[3]) < .15 and previous[1] < .05 else 0
        )
        restart = self.stopped_updates >= 5
        if restart:
            self.stopped_updates = 0
        # A stop may be deliberate steering preparation. Let reference()
        # revalidate an existing connector before forcing a fresh search.
        had_connector = (self.planner.connector_reference is not None
                         and self.planner.cached_guide_kind == 'forward_connector')
        ref = self.planner.reference(planned, obstacles, progress,
                                     force_connector=restart and not had_connector)
        if ref is None:
            return np.array([previous[0], 0.]), {
                'status': 'guide_unavailable',
                'reference_failure': self.planner.reference_failure,
            }
        repair = "not_needed"
        if self.planner.guide_kind == "forward_connector":
            if geometry is None:
                geometry = perceived_geometry(world, state, scan, obstacles)
            ref, repair = self.validate_connector(ref, planned, progress, obstacles, geometry)
        motion = self.forecast(ref, planned, state, previous, scan)
        preview_extended = False
        if (self.planner.guide_kind == "lateral_dp" and self.planner.reference_reused
                and not obstacles and planned[3] < .5 * ref[0, 4]):
            extended, _ = self.planner.extend_lateral_preview(
                ref, self.planner.connector_body_yaw, np.empty((0, 4)),
                np.asarray(world.mapcfg["origin"][:2]), world.mapcfg["resolution"],
            )
            if extended is not ref:
                # Estimate speed from the full preview while preserving the
                # steering forecast from the committed guide. Project the
                # combined plan against the usual braking envelope.
                motion[:, 1] = np.maximum(
                    motion[:, 1], self.forecast(extended, planned, state, previous, scan)[:, 1]
                )
                preview_extended = True
        plan = decode_forecast(planned, previous[0], motion, self.params)
        raw = plan[0]
        command = np.array([
            np.clip(raw[0], max(-.36, previous[0] - .075), min(.36, previous[0] + .075)),
            np.clip(raw[1], 0., 5.),
        ])
        return command, {'status': 'mlp', 'guide_kind': self.planner.guide_kind,
                          'previous_command': previous.tolist(), 'raw_command': raw.tolist(),
                         'predicted_plan': plan.tolist(), 'alternate_plans': [],
                         'connector_recheck': repair, 'preview_extended': preview_extended}

    def forecast(self, ref, planned, state, previous, scan):
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ref[:, :2], axis=0), axis=1))]
        valid = DISTANCES <= distances[-1] + 1e-9
        dx, dy = (ref[:, :2] - planned[:2]).T
        c, s = np.cos(planned[4]), np.sin(planned[4])
        points = np.zeros((20, 5))
        for col, values in enumerate((c * dx + s * dy, -s * dx + c * dy, ref[:, 3], ref[:, 4])):
            points[valid, col] = np.interp(DISTANCES[valid], distances, values)
        points[:, 4] = valid
        w = self.weights
        x = np.r_[points.ravel(), state[[3, 5, 2]], previous, lidar_sectors(scan),
                  planned[[2, 3, 5, 6]]].astype(np.float32)
        x = (x - w['x_mean']) / w['x_std']
        for layer in (0, 2):
            x = np.maximum(x @ w[f'{layer}.weight'].T + w[f'{layer}.bias'], 0)
        return (x @ w['4.weight'].T + w['4.bias']).reshape(8, 3) * w['y_std'] + w['y_mean']

    def validate_connector(self, ref, planned, progress, obstacles, geometry):
        planner = self.planner
        world = planner.w
        origin = np.asarray(world.mapcfg["origin"][:2])
        resolution = world.mapcfg["resolution"]
        body = planner.connector_body_yaw
        nominal_safe = reference_safe(ref, body, world.signed, origin, resolution, geometry)
        nominal_margin = connector_obstacle_clearance(ref, body, world.signed, origin, resolution, geometry)
        if nominal_safe and nominal_margin >= BRAKING_OBSTACLE_MARGIN:
            self.last_connector_attempt = None
            return ref, "not_needed"

        # Retry when the obstacle estimate changes or the vehicle has moved.
        # The geometric recheck above is still performed every cycle.
        boxes = tuple((b['x'], b['y'], b.get('theta', 0.0), b.get('half_size', 0.15))
                      for b in obstacles)
        last = self.last_connector_attempt
        if last is not None and last[0] == boxes and np.linalg.norm(planned[:2] - last[1]) < 0.2:
            return ref, "awaiting_new_observation"
        self.last_connector_attempt = boxes, planned[:2].copy()
        reused = planner.reference_reused
        for padding in (BRAKING_OBSTACLE_MARGIN, 0.0):
            planning_boxes = [dict(box, half_size=box.get("half_size", 0.15) + padding)
                              for box in obstacles]
            replacement = planner.reference(planned, planning_boxes, progress, force_connector=True)
            if replacement is None:
                continue
            candidate_body = planner.connector_body_yaw
            if not reference_safe(
                replacement, candidate_body, world.signed, origin, resolution, geometry
            ):
                continue
            margin = connector_obstacle_clearance(
                replacement, candidate_body, world.signed, origin, resolution, geometry
            )
            if not nominal_safe or margin >= max(BRAKING_OBSTACLE_MARGIN, nominal_margin):
                return replacement, "replanned"

        # Preserve the prior guide for neural context. As before, actual
        # commands must still pass the local braking projection.
        planner.connector_reference = ref
        planner.connector_body_yaw = body
        planner.cached_guide_kind = "forward_connector"
        planner.guide_kind = "forward_connector"
        planner.reference_reused = reused
        return ref, "no_replacement"

    def project_plan(self, planned, previous, geometry, proposal, plan):
        world = self.planner.w
        proposal, plan, skipped = resume_prefix(planned, previous, proposal, plan)
        action, outcome, margin = project_sequence(
            proposal, plan, planned, previous, self.params, world.signed,
            np.asarray(world.mapcfg["origin"][:2]), world.mapcfg["resolution"], geometry
        )
        return action, outcome, margin, skipped

    def command(self, planned, state, obstacles, hint, previous, scan, stamp_ns):
        geometry = perceived_geometry(self.planner.w, state, scan, obstacles)
        proposal, info = self.act(planned, state, obstacles, hint, previous, scan, geometry)
        last_stamp = self.last_sample_ns
        self.last_sample_ns = stamp_ns
        if info["status"] != "mlp":
            self.stationary_since_ns = None
            return proposal, info

        action, outcome, margin, skipped = self.project_plan(
            planned, previous, geometry, proposal, np.asarray(info["predicted_plan"])
        )
        stationary = outcome < 2 and abs(state[3]) < 0.12 and action[1] <= 0.05
        if not stationary:
            self.stationary_since_ns = None
        elif self.stationary_since_ns is None or not 0 < stamp_ns - last_stamp <= 250_000_000:
            self.stationary_since_ns = stamp_ns
        # Allow 1 ms of timestamp jitter around two 100 ms control periods.
        waited = stationary and stamp_ns - self.stationary_since_ns >= 199_000_000
        chosen = 0
        if outcome == 2 or waited:
            low = max(-0.36, previous[0] - 0.075)
            high = min(0.36, previous[0] + 0.075)
            best = None
            for head, values in enumerate(info["alternate_plans"], 1):
                plan = np.asarray(values)
                head_proposal = np.array([np.clip(plan[0, 0], low, high), np.clip(plan[0, 1], 0.0, 5.0)])
                candidate, result, clearance, head_skip = self.project_plan(
                    planned, previous, geometry, head_proposal, plan
                )
                if result < 2 and candidate[1] > 0.05 and (best is None or clearance > best[0]):
                    best = (clearance, head, candidate, result, head_skip)
            if best is not None:
                margin, chosen, action, outcome, skipped = best

        info.update(chosen_head=chosen, stationary_alternate_check=bool(waited),
                    projected=bool(outcome), projection_outcome=int(outcome),
                    predicted_margin_m=float(margin), policy_command=proposal.tolist(),
                    launch_prefix_skip=int(skipped))
        return action, info

