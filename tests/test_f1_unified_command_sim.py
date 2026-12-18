"""Command recipe/scorer checks, without any trained weights."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_unified_command_recipe as R
import f1_unified_command_score as M
import f1_unified_command_sim as Sim


class Generator:
    def cadence_for(self, mode, speed):
        return 2.

    def step(self, phase, cadence, cmd, mode):
        return dict(z=.65, roll=0., pitch=0., q=np.zeros(29), contact=[0., 1.])


def test_frozen_plans_compile_and_roundtrip(tmp_path):
    _, plans = Sim.recipes()
    assert Sim.main(["--plans-only", "--out", str(tmp_path / "plans")]) == 0
    assert json.loads((tmp_path / "plans/summary.json").read_text())["pass"] is False
    for key, (timeline, spans) in plans.items():
        folder = tmp_path / key
        folder.mkdir()
        path, trace = Sim.compile_session(Generator(), timeline, folder)
        d, info = Sim.S.load_reference(path)
        assert info["frames_total"] == timeline["frames"] == len(trace["frames"])
        with np.load(folder / "stream.npz") as stream:
            np.testing.assert_array_equal(stream["q"], d["q"])
        if key == "speeds":
            assert len(spans) == 10
            ramp = spans[-2]
            cmds = np.array([f["command_target"][0] for f in trace["frames"][ramp["lo"]:ramp["hi"]]])
            assert cmds.max() == 1.4 and len(np.unique(cmds)) >= 151
            assert trace["frames"][-1]["source"] == "stand"
            continue
        events = [e for e in trace["events"] if e["event"] == "switch" and e["requested_f"] > 0]
        assert [tuple(e["path"]) for e in events] == list(R.SWITCH_PATHS)
        assert [e["effective_f"] for e in events] == [s["lo"] for s in spans[1:]]
        for span in (s for s in spans if "clip" in s):
            frames = trace["frames"]
            Sim.validate_playback(frames, span)
            a, b = span["lo"], span["hi"]
            assert frames[a]["phase"] is None and frames[a]["locogen_next_phase"] is not None
            if span["mode"] == "charleston":
                assert b-a == 1016 and frames[b-1]["clip_frame"] == 1015
            good = frames[b-1]["clip_frame"]
            frames[b-1]["clip_frame"] = good-1
            with pytest.raises(ValueError, match="authored frame"):
                Sim.validate_playback(frames, span)
            frames[b-1]["clip_frame"] = good


def test_v1_distinguishes_command_reference_and_execution_at_full_precision():
    plan, spans = R.speed_plan()
    n = plan["frames"]
    command = np.zeros((n, 3))
    for e in plan["events"]:
        command[e["f"]:] = e["cmd"]
    ref = command.copy()
    robot = command.copy()
    a, b = spans[0]["lo"], spans[0]["hi"]
    robot[a+50:b, 0] += .20001
    robot[a:a+50] += 9  # initial transient ignored only by velocity
    ref[a+50:b, 0] += .09
    rows = []
    result = M.v1(rows, {"success": True}, {"tilt": np.r_[.50001, np.zeros(n-1)]},
                  {"ref_vel": ref, "robot_vel": robot}, spans, command,
                  {s["label"]: {"stance_speed_mean_m_s": .3} for s in spans})
    stats = result["vx_0.3"]
    assert stats["cmd_to_ref_mae"][0] == pytest.approx(.09)
    assert stats["ref_to_robot_mae"][0] == pytest.approx(.11001)
    assert stats["cmd_to_robot_mae"][0] == pytest.approx(.20001)
    assert len([r for r in rows if not r["passed"]]) == 2


def test_heading_velocity_and_yaw_wrap():
    yaw = np.pi/2 + np.arange(80)*.04
    quat = np.c_[np.cos(yaw/2), np.zeros((80, 2)), np.sin(yaw/2)]
    world = np.c_[.5*np.cos(yaw), .5*np.sin(yaw), np.zeros(80)]
    v = M.velocity(np.zeros((80, 3)), quat, world)
    np.testing.assert_allclose(v, np.tile([.5, 0, 2.], (80, 1)), atol=1e-8)


def test_v2_requires_contiguous_walk_band():
    d = {k: np.zeros((250, 3)) for k in ("ref_vel", "robot_vel")}
    d["robot_vel"][30:54, 0] = 1.0
    d["robot_vel"][100:, 0] = 1.0
    rows = []
    out = M.v2_walk(rows, dict(lo=0, hi=250, vx=1., tol=.2, label="walk"), d)
    assert out["entry_s"] == 2.0 and rows[-1]["passed"]
    d["robot_vel"][100, 0] = .79
    rows = []
    assert M.v2_walk(rows, dict(lo=0, hi=250, vx=1., tol=.2, label="walk"), d)["entry_s"] is None
    assert not rows[-1]["passed"]


def test_v3_missing_baseline_and_a4_cannot_pass():
    values = dict(joint_err_rad=.05, body_err_local_m=.03, max_tilt_rad=.1)
    rows = []
    M.v3(rows, "dance", values, {}, {})
    assert not any(r["passed"] for r in rows)
    rows = []
    M.v3(rows, "dance", values, dict(**dict.fromkeys(values, 0.), complete=True, success=True, frames_played=1016),
         dict(A1=True, A2=True, A3=True, A4=False, A5=True))
    assert [r["item"] for r in rows if not r["passed"]] == ["dance A4"]


def test_v4_exact_joint_threshold_duration_and_window():
    e = np.full(100, .151)
    e[5:14] = .15  # nine samples are not 0.2 s
    e[25:35] = .15
    tilt = np.zeros_like(e)
    tilt[49] = .55
    tilt[50] = .99
    result = M.switch_metrics(e, tilt, 0, 99)
    assert result == dict(settle_s=.5, confirm_f=34, joint_peak_rad=.151, tilt_peak_rad=.55)
    e[:] = .151
    e[50:60] = .15
    assert M.switch_metrics(e, tilt, 0, 99)["settle_s"] == 1
    assert M.switch_metrics(e, tilt, 0, 59)["settle_s"] is None
    e[50] = .151
    e[60] = .15
    assert M.switch_metrics(e, tilt, 0, 99)["settle_s"] is None


def test_v4_nonvacuous_coverage_and_exact_fraction():
    switches = [dict(path=p, settle_s=.5 if i<5 else 1., joint_peak_rad=.5, tilt_peak_rad=.5)
                for i, p in enumerate(R.SWITCH_PATHS)]
    for data, passed in ((switches, True), (switches[:-1], False), ([], False)):
        rows = []
        M.v4(rows, data)
        assert all(r["passed"] for r in rows) == passed
    switches[0]["settle_s"] = .52
    rows = []
    M.v4(rows, switches)
    assert [r["item"] for r in rows if not r["passed"]] == ["fraction settling by 0.5 s"]


def test_flight_support_and_missing_timing(tmp_path):
    z = np.zeros((15, 2))
    z[2] = .04
    z[4:6] = .031
    z[7:10] = .03
    z[11:14, 0] = .15
    assert Sim.flight(z, 0, len(z))["runs"] == [[4, 6]]
    foot = np.zeros((20, 2, 3))
    foot[:, 0, 0] = np.arange(20)*.02
    assert Sim.skate(foot)["stance_speed_mean_m_s"] == pytest.approx(.5)
    assert Sim.skate(foot[:4])["stance_speed_mean_m_s"] is None
    rows = []
    trace = dict(frames=[{"source_ms": .5}]*3, preprocess_ms=.75)
    t = Sim.timing_report(rows, trace, (np.array([4., 4.]), np.array([3., 3., 3.]), .75), tmp_path)
    assert all(r["passed"] for r in rows) and t["loop_ms"]["p99"] == 5.
    with pytest.raises(ValueError):
        M.distribution([float("nan")])


def test_missing_or_discontinuous_replay_never_scores():
    x = dict(frames=np.array([0, 1]), time=np.array([0., .02]), sub_frame=np.array([1]*4),
             sub_step=np.arange(1, 5), sub_time=np.arange(1, 5)*.005, q=np.zeros((2, 29)))
    sim = {"complete": True, "frames_played": 2}
    Sim.validate_record(x, sim, 2)
    with pytest.raises(ValueError, match="physics record"):
        Sim.validate_record(dict(x, sub_time=x["sub_time"][:-1]), sim, 2)
    with pytest.raises(ValueError, match="nonfinite"):
        Sim.validate_record(dict(x, q=np.full((2, 29), np.nan)), sim, 2)


@pytest.mark.parametrize("history", (10, 20))
def test_cpu_timed_replay_with_fixture_actor(tmp_path, history):
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    from test_f1_unified_tracker import fixture_onnx

    graph = tmp_path / "fixture.onnx"
    fixture_onnx(graph, history)
    plan = {"frames": 14, "events": [{"f": 0, "cmd": [.3, 0, 0]}]}
    ref, trace = Sim.compile_session(Generator(), plan, tmp_path)
    x, sim, timing = Sim.replay(ref, Sim.P.session(graph), tmp_path, timed=True)
    assert sim["complete"] and len(x["sub_time"]) == 52
    assert sim["observation_history"] == history and x["obs_history"].shape == (14, history, 99)
    rows = []
    assert Sim.timing_report(rows, trace, timing, tmp_path)["loop_ms"]["n"] == 13
    assert len(rows) == 3


def test_cpu_foot_geometry_and_d2_limits_fallback(tmp_path):
    pytest.importorskip("mujoco")

    class CpuFixture:
        def get_inputs(self):
            from types import SimpleNamespace
            return [SimpleNamespace(name="obs_history", shape=[1, 10, 99])]

        def run(self, outputs, inputs):
            return [np.zeros((1, 29), dtype=np.float32)]

    n = 70
    ref, trace = Sim.compile_session(Generator(), {"frames": n, "events": [{"f": 0, "cmd": [.3, 0, 0]}]}, tmp_path)
    x, sim, timing = Sim.replay(ref, CpuFixture(), tmp_path, timed=True)
    assert x["foot"].shape == (n, 2, 3) and Sim.feet(x)["ref_sole_min"].shape == (n, 2)
    pose = M.pose(x, M.derived(x), 0, n, fell=sim["fell_at"] is not None)
    w = Sim.geometry(x, dict(lo=0, hi=n, label="fixture"), tmp_path, pose, "walk")
    assert sorted(w) == [f"W{i}" for i in range(1, 10)]
    assert Sim.timing_report([], trace, timing, tmp_path)["loop_ms"]["n"] == n-1
