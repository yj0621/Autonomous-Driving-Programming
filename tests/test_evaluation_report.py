from evaluation_report import aggregate, compare_implementations, readme_lines


def run(obstacles, laps, best, name):
    return {
        "official_format": {"map": "berlin", "obstacle_count": obstacles},
        "highest_consecutive_conflict_free_lap_count": laps,
        "best_lap_time_within_highest_count": best,
        "_result_file": name,
    }


def test_prefers_lap_count_before_lap_time():
    report = aggregate([run(1, 3, 8.0, "fast"), run(1, 4, 12.0, "long")])
    assert report["obs1"]["selected_result"] == "long"
    assert report["obs1"]["highest_lap_count"] == 4
    assert report["obs1"]["best_lap_time"] == 12.0


def test_breaks_equal_count_tie_with_best_lap():
    report = aggregate([run(3, 5, 12.0, "slow"), run(3, 5, 11.0, "fast")])
    assert report["obs3"]["selected_result"] == "fast"


def test_readme_has_required_six_fields():
    text = readme_lines(aggregate([run(1, 1, 10.0, "one")]))
    assert "obs1_best_lap_time: 10.0" in text
    assert "obs3_highest_lap_count: 0" in text
    assert "obs5_best_lap_time: null" in text


def test_reports_parameter_changes_across_runs():
    first = run(1, 1, 10.0, "one")
    second = run(3, 1, 11.0, "three")
    first["configuration_fingerprint"] = "aaa"
    second["configuration_fingerprint"] = "bbb"
    report = aggregate([first, second])
    assert report["configuration_consistent"] is False


def test_comparison_keeps_ours_and_teammate_separate():
    ours = run(1, 4, 10.0, "ours")
    ours["fixed_configuration"] = {"algorithm": "PP"}
    teammate = run(1, 10, 15.0, "team")
    teammate["fixed_configuration"] = {"implementation": "teammate_tln_mpcc"}
    comparison = compare_implementations([ours, teammate])
    assert comparison["ours_PP"]["obs1"]["highest_lap_count"] == 4
    assert comparison["teammate_tln_mpcc"]["obs1"]["highest_lap_count"] == 10


def test_comparison_does_not_mix_gt_and_sensor_results():
    gt = run(1, 10, 10., 'old')
    gt['fixed_configuration'] = {'algorithm': 'PP', 'pose_source': 'gt'}
    sensor = run(1, 2, 15., 'new')
    sensor['fixed_configuration'] = {'algorithm': 'PP', 'pose_source': 'sensor'}
    comparison = compare_implementations([gt, sensor])
    assert comparison['ours_PP_gt']['obs1']['highest_lap_count'] == 10
    assert comparison['ours_PP_sensor']['obs1']['highest_lap_count'] == 2
