import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import f1_unified_fixed_suite as suite
from tools import f1_unified_stack as stack


EVIDENCE = suite.REPO / "docs/f1_unified_evidence"


def write_reference(path, *, named=True):
    names, *_ = stack.tables()
    q = np.zeros((2, len(names)))
    q[0, names.index("left_ankle_pitch_joint")] = -.125
    q[0, names.index("left_ankle_roll_joint")] = .625
    q[1, names.index("left_ankle_pitch_joint")] = .8  # Frame 1 must not affect this diagnostic.
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, fps=25, joint_pos=q, body_pos_w=np.zeros((2, 1, 3)),
             body_quat_w=np.tile([1., 0., 0., 0.], (2, 1, 1)),
             **({"joint_names": names} if named else {}))


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path / "prepared"
    root.mkdir()
    manifest = suite.REPO / "docs/f1_unified_data/prepared-manifest.json"
    (root / "manifest.json").write_bytes(manifest.read_bytes())
    for relative, original in (("train/charleston/ref6.npz", "work/d2/ref6/charleston.npz"),
                               ("targets/charleston/m16.npz", "work/d2/final/charleston.npz")):
        path = root / relative
        path.parent.mkdir(parents=True)
        path.write_bytes((suite.REPO / original).read_bytes())
    for i, (_, _, _, path) in enumerate(suite.representatives(root)):
        write_reference(path, named=(i % 2 == 0))
    return root


def test_preflight_reports_all_rows_and_exact_historical_conflicts(prepared, tmp_path, monkeypatch):
    selected = [*suite.official(prepared), *suite.representatives(prepared)]
    missing, invalid = selected[-2][3], selected[-1][3]
    missing.unlink()
    invalid.write_bytes(b"not an NPZ")

    def unexpected_run(*args, **kwargs):
        pytest.fail("preflight-only must not run replay or scoring")

    monkeypatch.setattr(suite.subprocess, "run", unexpected_run)
    out = tmp_path / "diagnostics"
    assert suite.main(["--prepared", str(prepared), "--out", str(out), "--preflight-only"]) == 1
    assert {p.name for p in out.iterdir()} == {"preflight.json"}
    report = json.loads((out / "preflight.json").read_text())
    assert report["expected_rows"] == len(report["rows"]) == 26
    assert report["classification_counts"] == {"initial_hard_limit_clear": 21, "initial_hard_limit_conflict": 3,
                                               "missing_reference": 1, "invalid_reference": 1}
    assert [(r["id"], r["mode"], r["held_out"], r["reference"]) for r in report["rows"]] == [
        (name, mode, held, str(path)) for name, mode, held, path in selected]
    history = json.loads((EVIDENCE / "eval12.json").read_text())["rows"]
    for row, original in zip(report["rows"][:18], history[:18]):
        assert row["id"] == original["id"]
        assert row["reference_sha256"] == original["sim"]["sha256"]["reference"]
    conflicts = [dict(id=r["id"], reference_sha=r["reference_sha256"],
                      initial_margin_rad=r["frame0"]["min_margin_rad"]) for r in report["rows"]
                 if r["classification"] == "initial_hard_limit_conflict"]
    assert conflicts == json.loads((EVIDENCE / "initial-hard-limit-conflict.json").read_text())

    frame0 = report["rows"][18]["frame0"]
    assert frame0["value_by_tendon_rad"] == pytest.approx(dict(left_ankle_sum=.30, left_ankle_diff=-.55,
                                                             right_ankle_sum=0., right_ankle_diff=0.))
    assert frame0["margin_by_tendon_rad"] == pytest.approx(dict(left_ankle_sum=.29, left_ankle_diff=0.,
                                                              right_ankle_sum=.55, right_ankle_diff=.55))
    assert frame0["min_margin_rad"] == 0
    assert report["rows"][-2]["reference_sha256"] is None
    assert report["rows"][-1]["reference_sha256"] == hashlib.sha256(invalid.read_bytes()).hexdigest()
    assert all(r["frame0"] is None for r in report["rows"][-2:])


def test_normal_replay_uses_original_paths_and_preserves_historical_scoring(prepared, tmp_path, monkeypatch):
    out = tmp_path / "replay"
    history = json.loads((EVIDENCE / "eval12.json").read_text())
    expected = {r["id"]: r for r in history["rows"]}
    refs = {name: path for name, _, _, path in [*suite.official(prepared), *suite.representatives(prepared)]}
    replays, scores = [], []

    def replay_recorded_results(cmd, **kwargs):
        path = Path(cmd[cmd.index("--out") + 1])
        name = path.parent.name
        original = expected[name]
        assert refs[name].name == Path(original["reference"]).name
        if Path(cmd[1]).name == "f1_unified_run.py":
            assert json.loads((out / "preflight.json").read_text())["expected_rows"] == 26
            assert Path(cmd[cmd.index("--ref-npz") + 1]) == refs[name]
            assert "--project-ankle-target" in cmd
            Path(cmd[cmd.index("--json") + 1]).touch()
            path.with_name("trace_motion.npz").touch()
            replays.append(name)
            return SimpleNamespace(returncode=original["sim_exit"])
        assert Path(cmd[1]).name == "f1_unified_fixed_gates.py"
        assert Path(cmd[cmd.index("--reference") + 1]) == refs[name]
        assert cmd[cmd.index("--skill") + 1] == original["mode"]
        assert ("--held-out" in cmd) == original["held_out"]
        path.write_text(json.dumps(dict(gates=original["gates"], sim=original["sim"],
                                        pose_gates_pass=original["gates_exit"] == 0)))
        scores.append(name)
        return SimpleNamespace(returncode=original["gates_exit"])

    monkeypatch.setattr(suite.subprocess, "run", replay_recorded_results)
    assert suite.main(["--prepared", str(prepared), "--out", str(out), "--onnx", "tracker.onnx",
                       "--ckpt", "tracker.pt", "--project-ankle-target"]) == 1
    assert replays == scores == list(expected)
    for row in history["rows"]:
        row["reference"] = str(refs[row["id"]])
    assert json.loads((out / "summary.json").read_text()) == history
