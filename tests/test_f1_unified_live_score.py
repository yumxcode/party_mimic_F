"""Score live runner artifacts using fixture actors and a fixture plant."""
from copy import deepcopy

import numpy as np
import pytest

from test_f1_unified_live_sim import Actor, Generator, L, loop_double, read
import f1_unified_live_score as Score


def run_fixture(tmp_path, monkeypatch, name):
    loop_double(monkeypatch)
    monkeypatch.setattr(L.Sim, "optional_geometry", lambda *a: {f"A{i}": True for i in range(1, 6)})
    if name == "speeds":
        timeline, spans = L.R.speed_plan()
        clips = []
    else:
        clips = [tmp_path / "run.npz", tmp_path / "dance.npz"]
        run_asset = L.R.REPO / L.R.ASSETS["run"][0]
        run_n = len(Score.arrays(run_asset)["joint_pos"])
        for clip, n in zip(clips, (run_n, L.R.DANCE_FRAMES)):
            np.savez(clip, fps=50, joint_pos=np.tile(L.S.tables()[3], (n, 1)),
                     body_pos_w=np.tile([0., 0., .65], (n, 1, 1)),
                     body_quat_w=np.tile([1., 0., 0., 0.], (n, 1, 1)))
        timeline, spans = L.R.switch_plan(*clips, run_n)
    n, poll = L.timeline_source(timeline)
    root = tmp_path / "live"
    folder = root / name
    sim = L.replay_live(Generator(), Actor(), folder, frames=n+L.S.K+1,
                        event_source=poll, clips=clips, requested_spans=spans)
    assert sim["complete"], sim
    L.Sim.write(folder / "arrival_timeline.json", timeline)
    L.Sim.write(root / "summary.json", dict(sessions={name: {}}, environment={"fixture": True},
                                           sha256={"tracker": "fixture"}))
    return folder


def test_speed_cli_scores_full_record_and_uses_actual_integrated_timing(tmp_path, monkeypatch):
    source = run_fixture(tmp_path, monkeypatch, "speeds")
    n = read(source, "sim.json")["frames_total"]
    lag = L.S.K+1
    timing = dict(frame_start_ms=np.arange(n)*4.5, integrated_tick_ms=np.full(n-1, 4.5),
                  reference_tick_ms=np.full(n, .8), tracker_ms=np.full(n, 2.5), event_poll_ms=np.zeros(n),
                  startup_reference_ms=np.array([10_000.]), terminal_eval_ms=np.array([12.]))
    # One slow startup tick is part of the distributions, not a dropped warmup.
    timing["integrated_tick_ms"][0] = 23
    timing["frame_start_ms"][1:] += 18.5
    np.savez(source / "timing.npz", **timing)
    x = Score.arrays(source / "rollout.npz")
    x["tilt"][0] = .6
    np.savez(source / "rollout.npz", **x)
    (source / "effective_spans.json").unlink()  # Not an input to scoring.
    original = (source / "timing.npz").read_bytes()
    out = tmp_path / "scores"
    assert Score.main(["--live", str(source.parent), "--out", str(out)]) == 1
    report = read(out / "speeds", "score.json")
    assert report["status"] == "scored", report.get("error")
    assert report["coverage"] == dict(full=[0, n], startup=[0, lag], labeled=[lag, n], tail=[n, n])
    assert [(s["requested_f"], s["effective_f"]) for s in report["segments"][:2]] == [(0, lag), (250, 250+lag)]
    assert len(Score.arrays(out / "speeds" / "metrics.npz")["robot_vel"]) == n
    assert next(g for g in report["gates"] if g["item"] == "full max tilt rad")["passed"] is False
    assert report["v5"]["integrated_tick_ms"]["n"] == n-1
    assert report["v5"]["tracker_ms"]["n"] == n
    assert report["v5"]["integrated_ticks_over_20ms"] == 1
    assert report["v5"]["startup_reference_ms"]["mean"] == 10_000.
    assert report["v5"]["terminal_eval_ms"]["mean"] == 12.
    assert read(out, "summary.json")["sessions"]["speeds"]["gates"] == {"V1": False, "V5": True}
    assert original == (source / "timing.npz").read_bytes()


def test_switch_recipe_uses_visible_playback_and_request_clock(tmp_path, monkeypatch):
    source = run_fixture(tmp_path, monkeypatch, "ref6")
    trace = read(source, "live_trace.json")
    requested = read(source, "requested_spans.json")
    timeline = read(source, "arrival_timeline.json")
    spans, switches, _ = Score.recipe_effects("ref6", requested, timeline, trace)
    (source / "arrival_timeline.json").unlink()  # Programmatic replay_live does not produce it.
    lag = L.S.K+1
    x = Score.arrays(source / "rollout.npz")
    x["q"][:] = x["ref_q"]
    # Starts settling within the effective .5 s, but outside request + .5 s.
    for s in spans[1:]:
        x["q"][s["lo"]:s["lo"]+20, 0] += .2
    np.savez(source / "rollout.npz", **x)
    report = Score.score_directory("ref6", source, tmp_path / "scored")
    assert report["status"] == "scored", report.get("error")
    assert [tuple(s["path"]) for s in report["switches"]] == list(L.R.SWITCH_PATHS)
    assert any(e["path"] == ["stand", "walk"] for e in report["events"] if e["event"] == "switch")
    for expected, observed in zip(switches, report["switches"]):
        assert observed["latency_frames"] == lag
        assert observed["settle_from_effective_s"] == .4
        assert observed["settle_s"] == (lag+20)*L.R.DT
        assert observed["confirm_f"] == expected["effective_f"]+29
    assert not next(g for g in report["gates"] if g["item"] == "fraction settling by 0.5 s")["passed"]
    assert not next(g for g in report["gates"] if "from-reset baseline" in g["item"])["passed"]

    broken = deepcopy(trace)
    broken["events"] = [e for e in broken["events"] if e["event"] != "command_to_generator"]
    L.Sim.write(source / "live_trace.json", broken)
    blocked = Score.score_directory("ref6", source, tmp_path / "blocked")
    assert blocked["status"] == "unscored" and "command applications" in blocked["error"]
    assert blocked["v5"]["tracker_ms"]["n"] == len(trace["frames"])

    broken = deepcopy(trace)
    broken["frames"][spans[1]["lo"]+2]["clip_frame"] = 0
    L.Sim.write(source / "live_trace.json", broken)
    blocked = Score.score_directory("ref6", source, tmp_path / "bad_playback")
    assert blocked["status"] == "unscored" and "wrong authored frame" in blocked["error"]


def test_walk_entry_deadline_uses_request_but_samples_from_effect():
    lag = L.S.K+1
    d = {k: np.zeros((250+lag, 3)) for k in ("ref_vel", "robot_vel")}
    d["robot_vel"][:lag, 0] = 1.  # Old mode's samples do not start the hold.
    d["robot_vel"][lag+100:, 0] = 1.
    rows = []
    entry = Score.M.v2_walk(rows, dict(lo=lag, hi=250+lag, vx=1., tol=.2, label="walk"), d, requested_f=0)
    assert entry["entry_from_effective_s"] == 2.
    assert entry["entry_s"] == (100+lag)*L.R.DT
    assert not rows[-1]["passed"]


def test_baseline_hashes_and_incomplete_run(tmp_path, monkeypatch):
    baseline = tmp_path / "offline"
    folder = baseline / "m16" / "from_reset"
    folder.mkdir(parents=True)
    sha = {"m16": "dance", "xml": "xml", "tracker": "tracker"}
    L.Sim.write(baseline / "summary.json", dict(sha256=sha))
    L.Sim.write(folder / "sim.json", dict(success=True))
    assert Score.load_baseline("m16", baseline, dict(sha256=sha))["success"]
    with pytest.raises(ValueError, match="digest mismatch"):
        Score.load_baseline("m16", baseline, dict(sha256=dict(sha, tracker="other")))

    loop_double(monkeypatch)
    source = tmp_path / "failed"

    def poll(f):
        if f == 3:
            raise RuntimeError("fixture interruption")

    sim = L.replay_live(Generator(), Actor(), source, frames=20, event_source=poll)
    assert not sim["complete"]
    out = Score.score_directory("custom", source, tmp_path / "failed_score")
    assert out["status"] == "unscored" and not out["gates"]
    assert out["sim"]["error"]["message"] == "fixture interruption"
    assert "timing.npz" in out["inputs"]


def test_custom_run_keeps_rejected_and_not_yet_visible_inputs(tmp_path, monkeypatch):
    loop_double(monkeypatch)
    source = tmp_path / "custom"
    arrivals = {1: {"invalid": True}, 19: {"cmd": [.3, 0, 0]}}
    sim = L.replay_live(Generator(), Actor(), source, frames=20, event_source=arrivals.get)
    assert sim["complete"] and not sim["success"]
    report = Score.score_directory("custom", source, tmp_path / "custom_score")
    assert report["status"] == "diagnostic_only" and not report["gates"]
    assert [e["status"] for e in report["arrivals"]] == ["rejected", "accepted"]
    assert report["arrivals"][-1]["scheduled_f"] >= sim["frames_total"]
    assert not any(e["event"] == "command_to_generator" for e in report["events"])
