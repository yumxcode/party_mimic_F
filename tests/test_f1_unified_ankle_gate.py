from tools.f1_unified_command_sim import hard_ankle


def test_clean_session_with_ankle_overshoot_cannot_pass():
    report = {"complete": True, "success": True, "fell_at": None,
              "ankle": {"substeps": 40, "initial_min_margin_rad": .1, "violating_substeps": 1}}
    assert not hard_ankle(report)
    report["ankle"]["violating_substeps"] = 0
    report["ankle"]["initial_min_margin_rad"] = -.001
    assert not hard_ankle(report)
    report["ankle"]["initial_min_margin_rad"] = 0
    assert hard_ankle(report)
