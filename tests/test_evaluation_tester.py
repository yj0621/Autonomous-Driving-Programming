import json

from evaluation_tester import consecutive_clean_laps, summarize_scorer, write_summary


def lap(number, seconds, hits=0, partial=False):
    return {
        "lap": number,
        "time": seconds,
        "obstacle": hits,
        "wall": 0,
        "total": hits,
        "partial": partial,
    }


def test_counts_only_consecutive_clean_laps_before_conflict():
    laps = [lap(1, 12.0), lap(2, 11.5), lap(3, 10.0, hits=1), lap(4, 9.0)]
    assert [item["lap"] for item in consecutive_clean_laps(laps)] == [1, 2]


def test_partial_lap_breaks_the_credited_streak():
    assert consecutive_clean_laps([lap(1, 12.0, partial=True), lap(2, 9.0)]) == []


def test_best_time_is_selected_only_from_highest_count_streak():
    data = {
        "laps": [lap(1, 12.0), lap(2, 11.5), lap(3, 7.0, hits=1)],
        "collisions": {"obstacle": 1, "wall": 0, "total": 1},
        "collision_events": [{"kind": "obstacle"}],
    }
    result = summarize_scorer(data, obstacle_count=3, termination_reason="conflict_obstacle")
    assert result["highest_consecutive_conflict_free_lap_count"] == 2
    assert result["best_lap_time_within_highest_count"] == 11.5
    assert result["official_format"]["obstacle_count"] == 3


def test_zero_lap_run_has_no_best_time():
    result = summarize_scorer(
        {"laps": [], "collisions": {"total": 1}},
        obstacle_count=5,
        termination_reason="conflict_wall",
    )
    assert result["highest_consecutive_conflict_free_lap_count"] == 0
    assert result["best_lap_time_within_highest_count"] is None


def test_laps_completed_after_time_limit_are_not_credited():
    result = summarize_scorer({'laps': [lap(1, 100), lap(2, 81)]},
                             obstacle_count=1, termination_reason='time_limit')
    assert result['highest_consecutive_conflict_free_lap_count'] == 1
    assert result['best_lap_time_within_highest_count'] == 100


def test_lap_limit_is_enforced_in_final_json():
    result = summarize_scorer({'laps': [lap(i, 10) for i in range(1, 12)]},
                             obstacle_count=1, termination_reason='lap_limit')
    assert result['highest_consecutive_conflict_free_lap_count'] == 10


def test_summary_write_is_valid_json(tmp_path):
    output = tmp_path / "evaluation_result.json"
    write_summary(output, {"ok": True})
    assert json.loads(output.read_text()) == {"ok": True}


def test_fingerprint_ignores_variable_evaluation_inputs():
    base = {"algorithm": "PP", "map": "berlin", "seed": 1, "num_obstacles": 1,
            "planner_settings": {"track_margin_m": 0.2}}
    other_inputs = {**base, "seed": 99, "num_obstacles": 5}
    changed_parameter = {**base, "planner_settings": {"track_margin_m": 0.3}}
    first = summarize_scorer({}, obstacle_count=1, termination_reason="x", run_info=base)
    second = summarize_scorer({}, obstacle_count=5, termination_reason="x", run_info=other_inputs)
    changed = summarize_scorer({}, obstacle_count=1, termination_reason="x",
                               run_info=changed_parameter)
    assert first["configuration_fingerprint"] == second["configuration_fingerprint"]
    assert first["configuration_fingerprint"] != changed["configuration_fingerprint"]
