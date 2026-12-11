#!/usr/bin/env python3
"""Select submission results from EL evaluation runs."""

import argparse
import json
from pathlib import Path

from evaluation_tester import VALID_OBSTACLE_COUNTS


def select_condition(runs, obstacle_count):
    matching = [
        run for run in runs
        if run.get("official_format", {}).get("map") == "berlin"
        and run.get("official_format", {}).get("obstacle_count") == obstacle_count
        and run.get('valid_evaluation', True)
    ]
    if not matching:
        return None
    highest = max(
        int(run.get("highest_consecutive_conflict_free_lap_count", 0))
        for run in matching
    )
    finalists = [
        run for run in matching
        if int(run.get("highest_consecutive_conflict_free_lap_count", 0)) == highest
    ]
    timed = [
        run for run in finalists
        if run.get("best_lap_time_within_highest_count") is not None
    ]
    selected = min(
        timed,
        key=lambda run: float(run["best_lap_time_within_highest_count"]),
        default=finalists[0],
    )
    return {
        "highest_lap_count": highest,
        "best_lap_time": selected.get("best_lap_time_within_highest_count"),
        "selected_result": selected.get("_result_file"),
        "candidate_run_count": len(matching),
    }


def aggregate(runs):
    fingerprints = sorted({
        run["configuration_fingerprint"]
        for run in runs if run.get("configuration_fingerprint")
    })
    report = {
        "configuration_consistent": len(fingerprints) <= 1,
        "configuration_fingerprints": fingerprints,
    }
    report.update({
        f"obs{count}": select_condition(runs, count)
        for count in VALID_OBSTACLE_COUNTS
    })
    return report


def implementation_label(run):
    fixed = run.get("fixed_configuration", {})
    source = fixed.get('pose_source') or run.get('run_inputs', {}).get('pose_source')
    suffix = f'_{source}' if source else ''
    if fixed.get("implementation"):
        return str(fixed["implementation"]) + suffix
    if fixed.get("algorithm"):
        return f'ours_{fixed["algorithm"]}' + suffix
    return "unknown"


def compare_implementations(runs):
    grouped = {}
    for run in runs:
        grouped.setdefault(implementation_label(run), []).append(run)
    return {label: aggregate(group) for label, group in sorted(grouped.items())}


def read_results(paths):
    files = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(path.rglob("evaluation_result.json"))
        elif path.is_file():
            files.append(path)
    runs = []
    for path in sorted(set(files)):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_result_file"] = str(path.resolve())
        runs.append(data)
    return runs


def readme_lines(report):
    lines = ["[자체 평가 결과]"]
    for count in VALID_OBSTACLE_COUNTS:
        item = report[f"obs{count}"]
        best = "null" if item is None or item["best_lap_time"] is None else item["best_lap_time"]
        laps = 0 if item is None else item["highest_lap_count"]
        lines.append(f"obs{count}_best_lap_time: {best}")
        lines.append(f"obs{count}_highest_lap_count: {laps}")
    return "\n".join(str(line) for line in lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Choose the best official-format run for 1, 3, and 5 obstacles"
    )
    parser.add_argument("paths", nargs="+", help="result files or directories to scan")
    parser.add_argument("--json-output")
    parser.add_argument("--readme-output")
    parser.add_argument("--comparison-output",
                        help="write separate 1/3/5 results for each implementation")
    args = parser.parse_args()
    runs = read_results(args.paths)
    if not runs:
        parser.error("no evaluation_result.json files found")
    report = aggregate(runs)
    rendered_json = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    rendered_readme = readme_lines(report)
    if args.json_output:
        Path(args.json_output).write_text(rendered_json, encoding="utf-8")
    if args.readme_output:
        Path(args.readme_output).write_text(rendered_readme, encoding="utf-8")
    if args.comparison_output:
        comparison = compare_implementations(runs)
        Path(args.comparison_output).write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(rendered_json, end="")
    print(rendered_readme, end="")


if __name__ == "__main__":
    main()
