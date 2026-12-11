#!/usr/bin/env python3
"""EL final-project evaluation monitor and result summarizer.

The existing race_manager scorer remains the source of truth for lap timing and
collisions.  This node enforces the final evaluation limits and produces a
small, stable JSON result for comparing repeated runs.
"""

import argparse
import glob
import hashlib
import json
import os
import signal
import time
from pathlib import Path


VALID_OBSTACLE_COUNTS = (1, 3, 5)


def consecutive_clean_laps(laps):
    """Return clean laps up to the first conflict or invalid/partial lap."""
    clean = []
    for lap in laps:
        if lap.get("partial") or int(lap.get("total", 0)) != 0:
            break
        clean.append(lap)
    return clean


def summarize_scorer(data, *, obstacle_count, termination_reason,
                     limit_seconds=180.0, limit_laps=10, run_info=None):
    within_limits = []
    elapsed = 0.0
    for lap in data.get("laps", [])[:limit_laps]:
        elapsed += float(lap['time'])
        if elapsed > limit_seconds:
            break
        within_limits.append(lap)
    clean = consecutive_clean_laps(within_limits)
    best = min((float(lap["time"]) for lap in clean), default=None)
    collisions = data.get("collisions", {})
    summary = {
        "schema_version": 1,
        "official_format": {
            "map": "berlin",
            "obstacle_count": int(obstacle_count),
            "time_limit_seconds": float(limit_seconds),
            "lap_limit": int(limit_laps),
            "stop_on_first_conflict": True,
        },
        "termination_reason": termination_reason,
        "valid_evaluation": termination_reason in (
            'lap_limit', 'time_limit', 'conflict_obstacle', 'conflict_wall'
        ),
        "highest_consecutive_conflict_free_lap_count": len(clean),
        "best_lap_time_within_highest_count": best,
        "laps": data.get("laps", []),
        "collisions": collisions,
        "collision_events": data.get("collision_events", []),
        "source_race_result": data.get("_source"),
    }
    if run_info is not None:
        summary['run_inputs'] = {
            'seed': run_info.get('seed'),
            'start_pose': run_info.get('start_pose'),
            'pose_source': run_info.get('pose_source', 'gt'),
        }
        if isinstance(run_info.get("evaluation_fixed_configuration"), dict):
            fixed = dict(run_info["evaluation_fixed_configuration"])
        else:
            fixed = dict(run_info)
            # These are evaluation inputs, not controller/network parameter changes.
            for variable_input in (
                "seed", "num_obstacles", "start_pose", "recorded_topics", "rviz_fullscreen"
            ):
                fixed.pop(variable_input, None)
        encoded = json.dumps(fixed, sort_keys=True, separators=(",", ":")).encode()
        summary["fixed_configuration"] = fixed
        summary["configuration_fingerprint"] = hashlib.sha256(encoded).hexdigest()
    return summary


def load_latest_result(result_dir):
    candidates = sorted(glob.glob(os.path.join(result_dir, "race_result_*.json")))
    if not candidates:
        return {"laps": [], "collisions": {}}, None
    source = candidates[-1]
    with open(source, encoding="utf-8") as stream:
        data = json.load(stream)
    data["_source"] = source
    return data, source


def write_summary(path, summary):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)


def run_monitor(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from geometry_msgs.msg import PoseArray
    from std_msgs.msg import Int32, String

    class EvaluationMonitor(Node):
        def __init__(self):
            super().__init__("el_evaluation_tester")
            self.started = None
            self.armed_at = time.monotonic()
            self.laps = 0
            self.previous_collision = "none"
            self.finished = False
            self.reason = None
            self.create_subscription(Int32, "/sim/lap_count", self.on_lap, 10)
            self.create_subscription(String, "/sim/collision", self.on_collision, 10)
            self.create_subscription(
                PoseArray, '/sim/obstacles', self.on_obstacles,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            )
            self.create_timer(0.1, self.on_timer)
            self.get_logger().info(
                f"armed: berlin, {args.obstacles} obstacle(s), "
                f"{args.max_seconds:g} s or {args.max_laps} laps"
            )

        def on_obstacles(self, message):
            if args.ready_file and len(message.poses) == args.obstacles:
                Path(args.ready_file).touch()

        def on_lap(self, message):
            if self.finished:
                return
            if self.started is None and message.data == 0:
                self.started = time.monotonic()
                self.get_logger().info("start line crossed; evaluation clock started")
                return
            if self.started is not None and message.data > self.laps:
                self.laps = message.data
                if self.laps >= args.max_laps:
                    self.finish("lap_limit")

        def on_collision(self, message):
            kind = message.data
            rising = kind in ("obstacle", "wall") and self.previous_collision == "none"
            self.previous_collision = kind
            if rising and not self.finished:
                self.finish(f"conflict_{kind}")

        def on_timer(self):
            if (not self.finished and self.started is None and
                    time.monotonic() - self.armed_at >= args.start_timeout):
                self.finish("start_timeout")
            if (not self.finished and self.started is not None and
                    time.monotonic() - self.started >= args.max_seconds):
                self.finish("time_limit")

        def finish(self, reason):
            self.finished = True
            self.reason = reason
            self.get_logger().info(f"evaluation finished: {reason}")

    rclpy.init()
    node = EvaluationMonitor()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.2)
        if not node.finished:
            node.reason = "interrupted"
        # Let scorer handle the same final message and atomically replace its JSON.
        deadline = time.monotonic() + 1.0
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        node.reason = node.reason or "interrupted"
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        data, _ = load_latest_result(args.result_dir)
        run_info_path = Path(args.result_dir).parent / "run_info.json"
        run_info = None
        if run_info_path.exists():
            run_info = json.loads(run_info_path.read_text(encoding="utf-8"))
            speed_path = Path(args.result_dir).parent / "speed_scaling.yaml"
            if speed_path.exists():
                run_info["speed_scaling_sha256"] = hashlib.sha256(
                    speed_path.read_bytes()
                ).hexdigest()
        summary = summarize_scorer(
            data,
            obstacle_count=args.obstacles,
            termination_reason=node.reason or "interrupted",
            limit_seconds=args.max_seconds,
            limit_laps=args.max_laps,
            run_info=run_info,
        )
        write_summary(args.output, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser(description="Run the EL Berlin evaluation monitor")
    parser.add_argument("--obstacles", type=int, choices=VALID_OBSTACLE_COUNTS, required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seconds", type=float, default=180.0)
    parser.add_argument("--max-laps", type=int, default=10)
    parser.add_argument("--ready-file")
    parser.add_argument("--start-timeout", type=float, default=60.0)
    args = parser.parse_args()
    if args.max_seconds <= 0 or args.max_laps <= 0:
        parser.error("limits must be positive")
    return args


if __name__ == "__main__":
    run_monitor(parse_args())
