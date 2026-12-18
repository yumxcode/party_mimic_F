"""Live reference/goal contracts only, without tracker weights or physics."""
import hashlib

import numpy as np
import pytest

from tools import f1_unified_command as uc
from tools import f1_unified_command_recipe as recipe
from tools import f1_unified_live as live
from tools import f1_unified_stack as stack


class Runtime:
    def __init__(self):
        self.calls = 0
        self.output = np.empty(29)  # exercise runtime output-buffer reuse
        self.broken = False

    def cadence_for(self, mode, speed):
        assert mode == "walk"
        return 1.7 + speed / 2

    def step(self, phase, cadence, cmd, mode):
        self.calls += 1
        s = np.sin(phase * 2 * np.pi)
        self.output[:] = np.linspace(-.2, .2, 29) + (s + cmd[0] if mode == "walk" else -0.5)
        return dict(q=self.output, z=np.nan if self.broken else .7 + .03 * s, roll=.1 * s,
                    pitch=-.07, contact=[(.9 + .8 * s) / 2, (.9 - .8 * s) / 2])


class OfflineRuntime(Runtime):
    def step(self, *args):
        out = super().step(*args)
        return dict(out, q=out["q"].copy())


def same_tick(a, b):
    for name in ("root_p", "root_quat", "root_R", "q", "root_v", "root_w_local", "qd", "goal"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert (a.f, a.info, a.events, a.scheduled) == (b.f, b.info, b.events, b.scheduled)


@pytest.mark.parametrize("K", [1, 10, 23])
def test_each_tick_commits_exactly_one_pose_and_prefix_matches_offline(K, monkeypatch):
    rt = Runtime()
    stream = live.LiveReference(rt, K=K)
    compile_plan = uc.compile_plan

    def forbidden(*_, **__):
        pytest.fail("live path called the offline compiler or opened an asset")

    monkeypatch.setattr(uc, "compile_plan", forbidden)
    monkeypatch.setattr(uc, "_clip", forbidden)
    assert (stream.next_tick, stream.committed_through, rt.calls) == (0, K, K + 1)
    arrivals = {0: [.6, 0., .5], 1: [.7, 0., .5], 17: [-.4, .3, -.5], 58: [0, 0, 0]}
    prefix = []
    ticks = []
    for f in range(125):
        cmd = arrivals.get(f)
        out = stream.tick(f, {"cmd": cmd} if cmd is not None else None)
        ticks.append(out)
        assert (stream.next_tick, stream.committed_through, rt.calls) == (f + 1, f + K + 1, f + K + 2)
        assert stream.buffered_frames == K + 2
        if cmd is not None:
            assert out.scheduled == live.ScheduledInput(f, f + K + 1)
            assert out.scheduled.latency_frames == K + 1
            assert out.scheduled.latency_s == (K + 1) * live.DT
            prefix.append(dict(f=f + K + 1, cmd=cmd))
        else:
            assert out.scheduled is None
        if f in (0, 1, 10, 17, 18, 57, 58, 59, 90, 124):
            # Only the arrivals through the current tick, and exactly the
            # K+1 real lookahead poses, are supplied to the finite oracle.
            plan = compile_plan(OfflineRuntime(), dict(frames=f + K + 2, events=prefix), K=K)
            np.testing.assert_allclose(out.goal, plan.stream.goal(f), atol=2e-6, rtol=0)
            np.testing.assert_array_equal(out.q, plan.stream.q[f])
            np.testing.assert_array_equal(out.root_quat, plan.stream.root_quat[f])
    neutral = live.LiveReference(Runtime(), K=K).tick(0)
    assert ticks[0].info["source"] == "stand"
    np.testing.assert_array_equal(ticks[0].q, neutral.q)
    neutral_goal, requested_goal = (x.goal.reshape(K, 73) for x in (neutral, ticks[0]))
    np.testing.assert_array_equal(neutral_goal[:-1], requested_goal[:-1])
    np.testing.assert_array_equal(neutral_goal[-1, 15:44], requested_goal[-1, 15:44])
    assert not np.array_equal(neutral_goal[-1], requested_goal[-1])  # derivative uses f+K+1
    assert ticks[K + 1].info["source"] == "walk"
    assert ticks[-1].info["source"] == "stand"
    assert ticks[-1].info["phase"] == ticks[-2].info["phase"]
    applied = [e for out in ticks for e in out.events if e["event"] == "command_to_generator"]
    assert [(e["requested_f"], e["effective_f"]) for e in applied] == [(f, f + K + 1) for f in arrivals]


def test_pinned_full_clips_and_d2_goal_after_many_evictions(tmp_path, monkeypatch):
    assets = {key: recipe.REPO / recipe.ASSETS[key][0] for key in ("run", "ref6")}
    for key, path in assets.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == recipe.ASSETS[key][1]
    with np.load(assets["run"], allow_pickle=False) as x:
        n_run = len(x["joint_pos"])
    n_dance = recipe.DANCE_FRAMES
    K = stack.K
    run = dict(play=assets["run"], mode="run")
    dance = dict(play=assets["ref6"], mode="charleston", exit="hold")
    rt = Runtime()
    stream = live.LiveReference(rt, clips=assets.values())
    compile_plan = uc.compile_plan
    with monkeypatch.context() as no_disk:
        def forbidden(*_, **__):
            pytest.fail("no file loads or finite compilation during live control")

        no_disk.setattr(uc, "compile_plan", forbidden)
        no_disk.setattr(uc, "_clip", forbidden)
        no_disk.setattr(np, "load", forbidden)
        a = 66
        b = a + n_run + 44
        c = b + n_dance  # chain at the first uncommitted frame after dance
        d = c + n_run
        e = d + n_dance + 9  # hold dance before release
        arrivals = {0: dict(cmd=[.7, 0., .5]), a: run, a + 1: dict(cmd=[1.4, 0, 0]),
                    a + 2: dict(cmd=[-.4, .3, -.5]), b: dance, c: run, d: dance,
                    e: dict(release=True, cmd=[.5, 0, 0], label="release ref6")}
        ticks = []
        for f in range(e + 66):
            calls = rt.calls
            tick = stream.tick(f, arrivals.get(f))
            assert rt.calls - calls in (0, 1)
            assert stream.buffered_frames == K + 2
            ticks.append(tick)
    delay = K + 1
    a, b, c, d, e = (x + delay for x in (a, b, c, d, e))
    for start, n, mode in ((a, n_run, "run"), (b, n_dance, "charleston"),
                           (c, n_run, "run"), (d, n_dance, "charleston")):
        span = [t.info for t in ticks[start:start + n]]
        assert [x["clip_frame"] for x in span] == list(range(n))
        assert all(x["clip_state"] == "playback" and x["source"] == mode and x["clip_frames"] == n for x in span)
        assert all(x["locogen_next_phase"] == ticks[start - 1].info["locogen_next_phase"] for x in span)
        assert all(x["locogen_cadence_state"] == ticks[start - 1].info["locogen_cadence_state"] for x in span)
        assert all(x["effective_cmd"] is None for x in span)
        assert all(x["contact"] is None for x in span)  # source has no authored contacts
        np.testing.assert_array_equal(ticks[start].q, ticks[start - 1].q)
        np.testing.assert_allclose(ticks[start].root_p, ticks[start - 1].root_p, atol=1e-8)
        np.testing.assert_allclose(ticks[start].root_R, ticks[start - 1].root_R, atol=1e-8)
    assert all(t.info["clip_state"] == "hold" and t.info["clip_frame"] == 1015 for t in ticks[d + n_dance:e])
    paths = [tuple(ev["path"]) for tick in ticks for ev in tick.events
             if ev["event"] == "switch" and tick.f >= a]
    assert paths == list(recipe.SWITCH_PATHS)
    for f in (a, b, c, d, e):
        sw = next(ev for ev in ticks[f].events if ev["event"] == "switch")
        assert (sw["requested_f"], sw["effective_f"], sw["latency_frames"]) == (f - delay, f, delay)
    resume = ticks[a + n_run]
    assert resume.info["phase"] == ticks[a - 1].info["locogen_next_phase"]
    assert resume.info["cadence"] == ticks[a - 1].info["locogen_cadence_state"]
    assert resume.info["effective_cmd"] == [0, 0, 0]
    applied = next(ev for ev in resume.events if ev["event"] == "command_to_generator")
    assert applied["requested_f"] == a - delay + 2
    assert applied["latency_frames"] == n_run + delay - 2
    assert applied["target"] == [-.4, .3, -.5]
    superseded = ticks[a + 2].events[0]
    assert superseded["event"] == "command_superseded"
    assert superseded["requested_f"] == a - delay + 1

    plan = compile_plan(OfflineRuntime(), dict(frames=len(ticks), events=[dict(ev, f=f + delay)
                        for f, ev in arrivals.items()]))
    p, quat, q = (np.stack([getattr(t, name) for t in ticks]) for name in ("root_p", "root_quat", "q"))
    for key, array in (("root_p", p), ("root_quat", quat), ("q", q)):
        np.testing.assert_array_equal(array, getattr(plan.stream, key))
    # Independent D2 batch loader, including local velocity convention and
    # central differences at both source switches and long-evicted prefixes.
    file = tmp_path / "reference.npz"
    np.savez(file, fps=50, joint_pos=q, body_pos_w=p[:, None], body_quat_w=quat[:, None])
    ref, _ = stack.load_reference(file)
    for f in range(len(q) - K - 1):
        np.testing.assert_allclose(ticks[f].goal, stack.goal_at(ref, f), atol=8e-6, rtol=0)
        np.testing.assert_allclose(ticks[f].root_w_local, ref["root_w_local"][f], atol=8e-6, rtol=0)
        np.testing.assert_array_equal(ticks[f].qd, ref["qd"][f])
        np.testing.assert_array_equal(ticks[f].root_v, ref["root_v"][f])


def test_atomic_rejection_projected_ownership_and_known_contacts(tmp_path):
    K, n = 3, 6
    clip = tmp_path / "known.npz"
    np.savez(clip, fps=50, body_pos_w=np.tile([0., 0., .8], (n, 1, 1)),
             body_quat_w=np.tile([1., 0., 0., 0.], (n, 1, 1)), joint_pos=np.ones((n, 29)),
             contact=np.tile([.2, .8], (n, 1)))
    rt, control_rt = Runtime(), Runtime()
    stream, control = [live.LiveReference(r, K=K, clips=[clip]) for r in (rt, control_rt)]
    play = dict(mode="run", play=clip, exit="hold")

    def reject(f, ev, reason):
        before = stream.next_tick, stream.committed_through, stream.buffered_frames, rt.calls
        with pytest.raises(live.InputRejected, match=reason):
            stream.tick(f, ev)
        assert (stream.next_tick, stream.committed_through, stream.buffered_frames, rt.calls) == before

    def step(f, ev=None):
        a, b = stream.tick(f, ev), control.tick(f, ev)
        same_tick(a, b)
        return a

    reject(1, play, "expected control tick 0")
    reject(0, dict(play, play="other.npz"), "clip not prepared")
    reject(0, dict(play, scale=1), "invalid event")
    reject(0, dict(release=True, cmd=[.6, 0, 0], label="must not leak"), "completed clip")
    step(0, play)
    reject(0, play, "expected control tick 1")
    reject(1, play, "interrupt")  # tracker still sees stand; frontier is already playing
    reject(1, dict(release=True, cmd=[9, 0, 0]), "completed clip")
    reject(1, dict(cmd=[0, 0, np.nan]), "finite")
    reject(1, dict(cmd=[0, 0, 0], f=2), "arrival tick")
    reject(1, dict(cmd=[0, 0, 0], label=[]), "label")
    control_tick = step(1, dict(cmd=[.4, 0, 0]))
    # Changing returned arrays/metadata cannot modify a later goal or a switch anchor.
    control_tick.root_R[:] = 42
    control_tick.q[:] = 42
    control_tick.info["source"] = "invalid"
    control_tick.goal[:] = 42
    ticks = {f: step(f) for f in range(2, n)}
    assert ticks[4].info["contact"] == [.45, .45]
    assert ticks[4].info["contact_raw"] == [.2, .8]
    assert .2 < ticks[5].info["contact"][0] < .45
    # The clip is still visible as playback, but release is valid at its frontier.
    out = step(n, dict(release=True, cmd=[-.3, 0, 0]))
    assert out.info["clip_state"] == "playback"
    assert out.scheduled.scheduled_f == n + K + 1
    for f in range(n + 1, n + K + 1):
        assert step(f).info["clip_state"] == "playback"
    out = step(n + K + 1)
    assert out.info["source"] == "walk"
    assert out.info["effective_cmd"] == [0, 0, 0]
    assert out.info["command_target"] == [-.3, 0, 0]
    assert out.info["contact"] != out.info["contact_raw"]


def test_runtime_failure_is_fail_stop():
    rt = Runtime()
    ref = live.LiveReference(rt)
    rt.broken = True
    with pytest.raises(ValueError, match="height/tilt"):
        ref.tick(0)
    with pytest.raises(RuntimeError, match="stopped"):
        ref.tick(0)
