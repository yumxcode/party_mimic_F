"""Causal live physics wiring and scorer handoff, with no trained weights."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_unified_live_sim as L


class Generator:
    def __init__(self):
        self.calls = 0

    def cadence_for(self, mode, speed):
        return 2.

    def step(self, phase, cadence, cmd, mode):
        self.calls += 1
        q = L.S.tables()[3].copy()
        q[0] += .1 * np.sin(phase * 2 * np.pi)
        return dict(z=.65, roll=0., pitch=0., q=q, contact=[0., 1.])


class Actor:
    def __init__(self, history=10):
        self.history = history
        self.inputs = []

    def get_inputs(self):
        return [SimpleNamespace(name="obs_history", shape=[1, self.history, 99])]

    def run(self, outputs, inputs):
        self.inputs.append({k: v.copy() for k, v in inputs.items()})
        return [np.full((1, 29), .05, dtype=np.float32)]


def read(folder, name):
    return json.loads((folder / name).read_text())


def test_arrival_adapter_does_not_apply_future_inputs(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("offline compiler called")

    monkeypatch.setattr(L.C, "compile_plan", forbidden)
    n, source = L.timeline_source(dict(frames=20, events=[dict(t=.04, cmd=[.3, 0, 0]),
                                                          dict(f=19, cmd=[0, 0, 0])]))
    assert n == 20 and source(0) is None and source(1) is None
    assert source(2) == dict(cmd=[.3, 0, 0])
    assert source(19) == dict(cmd=[0, 0, 0]) and source(20) is None


def test_receipts_effects_and_rejections_are_distinguished(tmp_path):
    clip = tmp_path / "run.npz"
    np.savez(clip, fps=50, joint_pos=np.zeros((6, 29)), body_pos_w=np.tile([0., 0., .65], (6, 1, 1)),
             body_quat_w=np.tile([1., 0., 0., 0.], (6, 1, 1)))
    play = dict(play=clip, mode="run", exit="hold", label="run")
    arrivals = {0: play, 1: play, 2: dict(cmd=[.3, 0, 0]), 3: dict(cmd=[.6, 0, 0]),
                6: dict(release=True, label="walk")}
    source = L.TickSource(L.Live.LiveReference(Generator(), clips=[clip]), arrivals.get)
    delay = L.S.K + 1
    for f in range(delay + 10):
        source(f)
    trace = source.trace()
    records = trace["arrivals"]
    assert records[0]["scheduled_f"] == delay and records[0]["latency_s"] == pytest.approx(.22)
    assert records[1]["status"] == "rejected" and "scheduled_f" not in records[1]
    assert len(trace["frames"]) == delay + 10
    assert [f["source"] for f in trace["frames"][:delay]] == ["stand"] * delay
    assert [f["clip_frame"] for f in trace["frames"][delay:delay+6]] == list(range(6))
    applied = next(e for e in trace["events"] if e["event"] == "command_to_generator")
    assert (applied["requested_f"], applied["effective_f"], applied["latency_frames"]) == (3, delay+6, delay+3)
    assert any(e["event"] == "command_superseded" for e in trace["events"])
    spans = [dict(label="run", lo=0, hi=6), dict(label="walk", lo=6, hi=10)]
    assert [(s["lo"], s["hi"]) for s in L.effective_spans(spans, trace)] == [(delay, delay+6), (delay+6, delay+10)]
    with pytest.raises(ValueError, match="missing effective label"):
        L.effective_spans([dict(label="no effect", lo=0, hi=1)], trace)


def loop_double(monkeypatch):
    """Minimal plant double for testing control ordering without MuJoCo installed."""
    names, tracked, *_ = L.S.tables()
    bodies = tuple(dict.fromkeys((*tracked, "left_ankle_roll", "right_ankle_roll")))
    model = SimpleNamespace(joint=lambda n: SimpleNamespace(id=names.index(n)),
                            jnt_qposadr=np.arange(7, 36), jnt_dofadr=np.arange(6, 35),
                            actuator=lambda n: SimpleNamespace(id=names.index(n[6:])),
                            body=lambda n: SimpleNamespace(id=bodies.index(n)),
                            geom_bodyid=[], geom=lambda n: SimpleNamespace(id=0),
                            opt=SimpleNamespace(timestep=.005))

    def data(_):
        return SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35), qacc=np.zeros(35),
                               ctrl=np.zeros(29), time=0., warning=SimpleNamespace(number=np.zeros(4)),
                               xpos=np.zeros((len(bodies), 3)), xmat=np.tile(np.eye(3).ravel(), (len(bodies), 1)),
                               ncon=0)

    def step(model, d):
        d.qpos[7:] += .01 * (d.ctrl - d.qpos[7:])
        d.time += model.opt.timestep

    mj = SimpleNamespace(MjData=data, mj_step=step, mj_forward=lambda *a: None, mj_kinematics=lambda *a: None,
                         mjtWarning=SimpleNamespace(mjWARN_BADQPOS=0))
    monkeypatch.setitem(sys.modules, "mujoco", mj)
    monkeypatch.setattr(L.Run, "build_model", lambda: model)
    monkeypatch.setattr(L.Run, "ankle_monitor", lambda m: lambda q: (np.zeros(4), np.ones(4)))
    return mj


@pytest.mark.parametrize("history,plant", [(10, "double"), (10, "mujoco"), (20, "mujoco")])
def test_physics_loop_ticks_poll_once_and_use_live_goal(tmp_path, monkeypatch, history, plant):
    mj = loop_double(monkeypatch) if plant == "double" else pytest.importorskip("mujoco")
    runtime, actor = Generator(), Actor(history)
    calls, ticks, physics = [], [], []
    step = mj.mj_step
    tick = L.Live.LiveReference.tick

    def record_step(model, data):
        step(model, data)
        physics.append((float(data.time), data.qpos.copy()))

    def record_tick(self, f, event=None):
        result = tick(self, f, event)
        ticks.append(result)
        return result

    def forbidden(*args, **kwargs):
        pytest.fail("live replay attempted offline reference generation/loading")

    monkeypatch.setattr(mj, "mj_step", record_step)
    monkeypatch.setattr(L.Live.LiveReference, "tick", record_tick)
    monkeypatch.setattr(L.C, "compile_plan", forbidden)
    monkeypatch.setattr(L.S, "goal_at", forbidden)
    monkeypatch.setattr(L.S, "load_reference", forbidden)

    def poll(f):
        # Future events are not even requested until the previous action has
        # run all four substeps. Priming never polls this callback.
        assert len(physics) == f * L.S.SUBSTEPS
        assert len(actor.inputs) == len(calls) == len(ticks) == f
        assert runtime.calls == L.S.K + 1 + f
        calls.append(f)
        if f == 0:
            return dict(cmd=[.6, 0, 0], label="walk")
        if f == 2:
            # Dynamic command determined by actual plant output, not a timeline.
            return dict(cmd=[.3 if physics[-1][1][2] > .25 else -.3, 0, 0])
        return None

    folder = tmp_path / "live"
    n = 24
    sim = L.replay_live(runtime, actor, folder, frames=n, event_source=poll,
                        requested_spans=[dict(label="walk", lo=0, hi=n-L.S.K-1)])
    assert sim["complete"], sim
    assert calls == list(range(n)) and runtime.calls == n+L.S.K+1
    assert len(physics) == (n-1)*L.S.SUBSTEPS
    with np.load(folder / "rollout.npz") as x:
        assert x["obs_history"].shape == (n, history, 99)
        np.testing.assert_array_equal(x["goal"], np.stack([t.goal for t in ticks]))
        np.testing.assert_array_equal(x["goal"], np.concatenate([a["goal"] for a in actor.inputs]))
        np.testing.assert_array_equal(x["ref_q"], np.stack([t.q for t in ticks]))
        np.testing.assert_allclose(x["qpos"][1:], np.stack([v[1] for v in physics[3::4]]), atol=0, rtol=0)
        np.testing.assert_array_equal(x["obs_history"][1:, -1, 64:93], x["actions"][:-1])
        # Live goals retain actual lookahead, even at the terminal tick.
        assert x["goal"].shape == (n, 730) and not np.array_equal(x["goal"][-1], x["goal"][-2])
        L.Sim.validate_record(dict(x), sim, n)
    trace = read(folder, "live_trace.json")
    assert trace["committed_through"] == n+L.S.K
    assert trace["arrivals"][0]["scheduled_f"] == L.S.K+1
    assert read(folder, "effective_spans.json")[0]["lo"] == L.S.K+1
    assert read(folder, "scorer_handoff.json")["status"] == "unscored"
    with np.load(folder / "timing.npz") as t:
        assert t["integrated_tick_ms"].shape == (n-1,)
        assert t["reference_tick_ms"].shape == t["tracker_ms"].shape == (n,)
        assert np.all(t["integrated_tick_ms"] >= (t["reference_tick_ms"]+t["tracker_ms"]+t["event_poll_ms"])[:-1])
        assert t["terminal_eval_ms"].shape == (1,)


def test_inference_failure_does_not_poll_future_events(tmp_path, monkeypatch):
    loop_double(monkeypatch)
    actor = Actor()
    calls = []

    def poll(f):
        calls.append(f)
        return dict(cmd=[.3, 0, 0]) if f == 0 else None

    run = actor.run

    def fail(outputs, inputs):
        if len(actor.inputs) == 2:
            raise RuntimeError("fixture failure")
        return run(outputs, inputs)

    actor.run = fail
    folder = tmp_path / "partial"
    result = L.replay_live(Generator(), actor, folder, frames=30, event_source=poll)
    assert calls == [0, 1, 2]
    assert result["frames_played"] == 2 and not result["complete"]
    assert result["error"]["frame"] == 2 and result["error"]["stage"] == "inference"
    assert read(folder, "live_trace.json")["next_tick"] == 3
    assert (folder / "rollout.npz").exists()


def test_fixed_replay_and_equivalent_source_share_physics_loop(tmp_path, monkeypatch):
    loop_double(monkeypatch)
    n = 5
    reference = tmp_path / "fixed.npz"
    np.savez(reference, fps=50, joint_pos=np.tile(L.S.tables()[3], (n, 1)),
             body_pos_w=np.tile([0., 0., .65], (n, 1, 1)),
             body_quat_w=np.tile([1., 0., 0., 0.], (n, 1, 1)))
    d, _ = L.S.load_reference(reference)

    def source(f):
        return SimpleNamespace(f=f, goal=L.S.goal_at(d, f), **{k: a[f] for k, a in d.items()})

    def replay(d, **kwargs):
        rows, subs = [], []
        report = dict(fell_at=None, fell_at_s=None, frames_total=n)
        L.Run.replay(d, L.P.onnx_policy(Actor()), rows, subs, report, **kwargs)
        return rows, subs

    offline, live = replay(d), replay(None, frame_source=source, frames_total=n)
    for a, b in zip(offline, live):
        assert len(a) == len(b)
        for r, s in zip(a, b):
            assert r.keys() == s.keys()
            for k in r:
                np.testing.assert_array_equal(r[k], s[k])
