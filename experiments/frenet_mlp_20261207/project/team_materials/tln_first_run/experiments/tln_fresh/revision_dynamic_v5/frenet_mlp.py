"""CPU-only Frenet path tracking by a distilled MPCC policy."""
from pathlib import Path
import os

import numpy as np
from numba import njit
from collision_geometry import footprint_gaps

from sampled_mpcc import SampledMPCC, perceived_geometry, reference_safe
from command_projection import project_sequence, project_command, acceleration_limited_plan
from launch_decode import resume_prefix
from lidar_context import lidar_sectors
from motion_decoder import decode_forecast

DISTANCES = np.linspace(0.0, 8.4, 20)
BRAKING_OBSTACLE_MARGIN = 0.025
PROGRESS_SPEED_FLOOR = 1.50
PROGRESS_LATERAL_ACCEL = 2.60
PROGRESS_CAP_LATERAL_ACCEL = 5.00
PROGRESS_CURVATURE_LOOKAHEAD = 2.50


def progress_speed_floor(reference):
    """Set a modest motion floor only where the map path can support it."""
    path = np.asarray(reference[:, :2], dtype=np.float64)
    if len(path) < 3:
        return 0.0, 0.0
    segments = np.diff(path, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    arc = np.r_[0.0, np.cumsum(lengths)]
    safe = (lengths[:-1] > 1e-5) & (lengths[1:] > 1e-5)
    cross = segments[:-1, 0] * segments[1:, 1] - segments[:-1, 1] * segments[1:, 0]
    denom = lengths[:-1] * lengths[1:] * np.maximum(lengths[:-1] + lengths[1:], 1e-6)
    curvature = np.zeros(len(lengths) - 1)
    curvature[safe] = 2.0 * cross[safe] / denom[safe]
    distance = (arc[1:-1] + arc[2:]) * .5
    nearby = np.abs(curvature[(distance >= .10) & (distance <= PROGRESS_CURVATURE_LOOKAHEAD)])
    max_curvature = float(np.max(nearby)) if len(nearby) else 0.0
    curve_cap = 4.2 if max_curvature < 1e-4 else float(np.sqrt(PROGRESS_CAP_LATERAL_ACCEL / max_curvature))
    floor_cap = 4.2 if max_curvature < 1e-4 else float(np.sqrt(PROGRESS_CAP_LATERAL_ACCEL / max_curvature))
    return min(PROGRESS_SPEED_FLOOR, floor_cap), max_curvature, curve_cap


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
        self.planner = SampledMPCC(world)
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
        self.last_reference = ref
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ref[:, :2], axis=0), axis=1))]
        valid = DISTANCES <= distances[-1] + 1e-9
        dx, dy = (ref[:, :2] - planned[:2]).T
        c, s = np.cos(planned[4]), np.sin(planned[4])
        points = np.zeros((20, 5))
        for col, values in enumerate((c * dx + s * dy, -s * dx + c * dy, ref[:, 3], ref[:, 4])):
            points[valid, col] = np.interp(DISTANCES[valid], distances, values)
        points[:, 4] = valid
        w = self.weights
        raw_input = np.r_[points.ravel(), state[[3, 5, 2]], previous, lidar_sectors(scan),
                          planned[[2, 3, 5, 6]]].astype(np.float32)
        x = (raw_input - w['x_mean']) / w['x_std']
        record_features = os.environ.get('TLN_RECORD_TRAINING_FEATURES') == '1'
        normalized_input = x.copy() if record_features else None
        raw_training_input = raw_input.copy() if record_features else None
        for layer in (0, 2):
            x = np.maximum(x @ w[f'{layer}.weight'].T + w[f'{layer}.bias'], 0)
        motion = (x @ w['4.weight'].T + w['4.bias']).reshape(8,3) * w['y_std'] + w['y_mean']
        plan = decode_forecast(planned, previous[0], motion, self.params)
        raw = plan[0]
        command = np.array([
            np.clip(raw[0], max(-.36, previous[0] - .075), min(.36, previous[0] + .075)),
            np.clip(raw[1], 0., 5.),
        ])
        info = {'status': 'mlp', 'guide_kind': self.planner.guide_kind,
                          'previous_command': previous.tolist(), 'raw_command': raw.tolist(),
                         'predicted_plan': plan.tolist(), 'alternate_plans': [],
                         'connector_recheck': repair}
        if normalized_input is not None:
            info['training_input_normalized'] = normalized_input.tolist()
            info['training_input_raw'] = raw_training_input.tolist()
        return command, info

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

    def project_plan(self, planned, previous, geometry, proposal, plan, lookahead=4):
        world = self.planner.w
        proposal, plan, skipped = resume_prefix(planned, previous, proposal, plan)
        action, outcome, margin = project_sequence(
            proposal, plan, planned, previous, self.params, world.signed,
            np.asarray(world.mapcfg["origin"][:2]), world.mapcfg["resolution"], geometry,
            lookahead
        )
        return action, outcome, margin, skipped

    def command(self, planned, state, obstacles, hint, previous, scan, stamp_ns):
        geometry = perceived_geometry(self.planner.w, state, scan, obstacles)
        proposal, info = self.act(planned, state, obstacles, hint, previous, scan, geometry)
        last_stamp = self.last_sample_ns
        self.last_sample_ns = stamp_ns
        if info["status"] != "mlp":
            self.stationary_since_ns = None
            # A temporarily unavailable map guide should not turn a moving
            # car's next speed target into an unplanned instantaneous stop.
            # Request a bounded deceleration, then run the same stop-feasibility
            # check used by the normal controller; true emergencies still win.
            target = max(0., min(float(previous[1]), float(planned[3]) - 1.8 * .1))
            fallback, outcome, margin = project_command(
                np.array([previous[0], target]), planned, previous, self.params,
                self.planner.w.signed,
                np.asarray(self.planner.w.mapcfg["origin"][:2]),
                self.planner.w.mapcfg["resolution"], geometry
            )
            info.update(projection_outcome=int(outcome), predicted_margin_m=float(margin),
                        longitudinal_smoothing={'max_deceleration_mps2': 1.8,
                                                'model_target_mps': 0.0,
                                                'rate_limited_target_mps': float(fallback[1]),
                                                'applied': bool(fallback[1] > 0.05)})
            return fallback, info

        model_proposal = proposal.copy()
        model_plan = np.asarray(info["predicted_plan"], dtype=np.float64)
        speed_floor, max_curvature, curve_speed_cap = progress_speed_floor(self.last_reference)
        # The reference's curvature is an upper speed constraint as well as a
        # cue for minimum progress. In v3 it only raised low targets; a newly
        # trained policy could therefore request 3+ m/s on a tight guide.
        policy_plan = model_plan.copy()
        policy_plan[:, 1] = np.minimum(policy_plan[:, 1], curve_speed_cap)
        policy_proposal = np.array([model_proposal[0], min(model_proposal[1], curve_speed_cap)])
        # The projection is a near-term safety check; the acceleration model
        # already predicts stopping feasibility. Extending every obstacle
        # forecast to 0.8 s repeatedly commits to braking before it is needed.
        projection_lookahead = 4
        governor = {
            "speed_floor_mps": float(speed_floor),
            "curve_speed_cap_mps": float(curve_speed_cap),
            "max_path_curvature_per_m": float(max_curvature),
            "model_target_mps": float(model_proposal[1]),
            "curvature_capped_target_mps": float(policy_proposal[1]),
            "projection_lookahead_steps": projection_lookahead,
            "accepted": False,
            "projection_outcome": None,
        }
        governed_action = None
        if speed_floor > policy_proposal[1] + .05:
            governed_plan = policy_plan.copy()
            governed_plan[:, 1] = np.maximum(governed_plan[:, 1], speed_floor)
            governed_plan = acceleration_limited_plan(governed_plan, planned[3], 1.8)
            governed_proposal = np.array([policy_proposal[0], governed_plan[0, 1]])
            candidate, candidate_outcome, candidate_margin, candidate_skipped = self.project_plan(
                planned, previous, geometry, governed_proposal, governed_plan,
                projection_lookahead
            )
            governor["projection_outcome"] = int(candidate_outcome)
            governor["projected_target_mps"] = float(candidate[1])
            governor["predicted_margin_m"] = float(candidate_margin)
            if candidate_outcome < 2 and candidate[1] > policy_proposal[1] + .05:
                governed_action = (candidate, candidate_outcome, candidate_margin, candidate_skipped)
                governor["accepted"] = True

        if governed_action is None:
            smooth_plan = acceleration_limited_plan(policy_plan, planned[3], 1.8)
            smoothing = {
                'max_deceleration_mps2': 1.8,
                'model_target_mps': float(policy_proposal[1]),
                'rate_limited_target_mps': float(smooth_plan[0, 1]),
                'applied': bool(abs(smooth_plan[0, 1] - policy_proposal[1]) > .02),
            }
            action, outcome, margin, skipped = self.project_plan(
                planned, previous, geometry,
                np.array([policy_proposal[0], smooth_plan[0, 1]]), smooth_plan,
                projection_lookahead
            )
        else:
            smoothing = {
                'max_deceleration_mps2': 1.8,
                'model_target_mps': float(policy_proposal[1]),
                'rate_limited_target_mps': float(governed_action[0][1]),
                'applied': bool(abs(governed_action[0][1] - policy_proposal[1]) > .02),
            }
            action, outcome, margin, skipped = governed_action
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
                    planned, previous, geometry, head_proposal, plan,
                    projection_lookahead
                )
                if result < 2 and candidate[1] > 0.05 and (best is None or clearance > best[0]):
                    best = (clearance, head, candidate, result, head_skip)
            if best is not None:
                margin, chosen, action, outcome, skipped = best

        info.update(chosen_head=chosen, stationary_alternate_check=bool(waited),
                    projected=bool(outcome), projection_outcome=int(outcome),
                    predicted_margin_m=float(margin), policy_command=policy_proposal.tolist(),
                    longitudinal_smoothing=smoothing,
                    launch_prefix_skip=int(skipped), speed_governor=governor)
        return action, info

