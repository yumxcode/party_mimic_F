"""Experimental policy ABI, native reference clock and CPU same-input parity."""
from importlib.util import find_spec
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_unified_export as E
import f1_unified_parity as P
import f1_unified_ppo as PPO
import f1_unified_run as R
import f1_unified_stack as S
from f1_unified_ground_phase import ground_phase
from scripts import f1_unified_fixed_suite as suite

torch = pytest.importorskip("torch")
from f1_unified_phase import GroundHeightActor, GroundHeightPhase, VERSION


@pytest.fixture
def d2_tensor_api(monkeypatch):
    pytest.importorskip("mujoco")
    stub = find_spec("mjlab") is None
    prior_modules = set(sys.modules)
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setenv("PM_LAZY_FK", "1")
    if stub:
        # Only type imports need robot here; exercise the real D2 tensor code, not an imitation policy.
        monkeypatch.setitem(sys.modules, "partymimic.robot", SimpleNamespace(MotionArrays=object, RobotSpec=object))
    try:
        E.training_api()
        yield sys.modules["partymimic.motion"]
    finally:
        if stub:
            for name in set(sys.modules) - prior_modules:
                if name == "partymimic" or name.startswith("partymimic."):
                    sys.modules.pop(name)


ACTOR_ARGS = dict(robot="f1", hist=S.H, goal_frames=S.K, pi_ref_skip=True, enc_hidden="16", dec_hidden="16")


def write_ref(path, n=14, z0=.61, fps=50):
    _, _, _, q0, _ = S.tables()
    t = np.arange(n, dtype=np.float64)
    p = np.stack((.00017 * t, -.00023 * t, z0 + .001713 * np.sin(t * .07)), axis=-1)
    q = np.broadcast_to(q0, (n, S.J)) + np.sin(t[:, None] * .05) * .02
    quat = np.stack((np.cos(t * .001), np.sin(t * .001), t * .0002, t * .0003), axis=-1)
    np.savez(path, fps=fps, joint_pos=q, body_pos_w=p[:, None], body_quat_w=quat[:, None])
    return p[:, 2].astype(np.float32)


def test_features_remove_speed_suppression_and_window_floor():
    g = torch.zeros(3, S.K, S.G // S.K)
    g[..., 3] = g[..., 6] = 1
    g[:, 1, 2] = .12  # high adjacent-row speed; unchanged height at row 0
    g[:, 4, 2] = -.12  # low window minimum must not affect other rows
    g[2, 6, 18] = .8
    z = torch.tensor([[.60], [.71], [.60]])
    flat = g.flatten(1)
    phase = GroundHeightPhase()(flat, z)
    for i in range(len(z)):
        # Probe independently computes the anchored sole positions (its speed-gated phase is not used).
        sole, _ = ground_phase(flat[i].tolist(), z[i].item())
        support = 1 / (1 + np.exp((np.asarray(sole) - .025) / .010))
        expected = np.c_[support, np.prod(1 - support, axis=1)]
        np.testing.assert_allclose(phase[i].numpy(), expected, atol=2e-6, rtol=0)
    assert torch.equal(phase[0, 0], phase[0, -1])
    assert phase[0, 0, 0] > .9 and phase[1, 0, 2] > .99


def test_native_motionlib_and_fixed_reference_clocks_match(tmp_path, d2_tensor_api):
    # 252 native frames have historically exposed runtime resampling dropping a final frame.
    paths = [tmp_path / f"{i}.npz" for i in range(2)]
    exact = [write_ref(paths[0], n=252), write_ref(paths[1], n=17, z0=.7)]
    lib = d2_tensor_api.MotionLib(paths, None, "cpu", lambda p: S.reference_samples(p, native_only=True),
                                 native_only=True)
    assert lib.clip_len.tolist() == [252, 17]
    assert lib.clip_start.tolist() == [0, 252]
    for clip, (path, z) in enumerate(zip(paths, exact)):
        d, _ = S.load_reference(path, native_only=True)
        ix = torch.arange(len(z)) + lib.clip_start[clip]
        np.testing.assert_array_equal(lib.root_p[ix, 2].numpy(), z)
        np.testing.assert_array_equal(d["root_p"][:, 2], z)
        np.testing.assert_allclose(lib.goal(ix, S.K).numpy(), np.stack([S.goal_at(d, f) for f in range(len(z))]),
                                   atol=1e-4, rtol=1e-4)
    write_ref(paths[0], fps=25)
    with pytest.raises(ValueError, match="native 50 Hz"):
        S.load_reference(paths[0], native_only=True)
    with pytest.raises(ValueError, match="native 50 Hz"):
        d2_tensor_api.MotionLib(paths, None, "cpu", S.reference_samples, native_only=True)


def test_rollout_minibatch_and_kl_use_stored_pre_reset_height(monkeypatch):
    torch.manual_seed(13)
    class Env:
        num_envs, device = 2, "cpu"
        motion = SimpleNamespace(goal=lambda f, k: f[:, None].float(), root_p=torch.zeros(12, 3))
        mdp = SimpleNamespace(critic_features=lambda s, f, xi: f[:, None].float() + xi)
        layout = SimpleNamespace(normalize=lambda x: x)

        def __init__(self):
            self.motion.root_p[:, 2] = .61 + torch.arange(12) * .0123
            self.f = torch.tensor([0, 8])
            self.ep_step = torch.zeros(2, dtype=torch.long)
            self.xi = torch.ones(2, 1)

        def state(self):
            return self.f[:, None].float() + 100  # simulator state cannot accidentally be the height

        observe = state

        def step_core(self, action):
            self.f.add_(1)
            self.ep_step.add_(1)
            done = self.f == 10
            return dict(r=action[:, 0] + .5, done=done, term=torch.zeros_like(done), f=self.f - 1,
                        s1=self.state(), xi=self.xi)

        def step_tail(self, out):
            self.f[out["done"]] = 5
            self.ep_step[out["done"]] = 0

    env = Env()
    original_z = env.motion.root_p[:, 2:3].clone()
    calls = []

    class Actor(torch.nn.Module):
        requires_ref_root_z = True

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(.01))

        def forward(self, hist, goal, ref_root_z):
            ix = goal[:, 0].long()
            assert torch.equal(hist[:, -1, 0], ix + 100)
            assert torch.equal(ref_root_z, original_z[ix])
            calls.append((torch.is_grad_enabled(), ix.tolist()))
            return self.w * ref_root_z

    class Critic(torch.nn.Module):
        norm = SimpleNamespace(mean=torch.zeros(2))

        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 1)

        def forward(self, x):
            assert x.shape[1] == 2  # features plus 730-equivalent goal, never height
            return self.linear(x).squeeze(-1)

    actor, critic = Actor(), Critic()
    std = torch.nn.Parameter(torch.tensor([-.5]))
    args = SimpleNamespace(rollout_steps=4, compile_mdp=False, gamma=.99, lam=.95,
                           epochs=1, minibatch_size=3, clip=.2, target_kl=.02)
    col = PPO.Collector(env, actor, critic, std, args, SimpleNamespace(H=2, O=1, K=1, G=1, J=1), lambda x: x)
    batch, adv, target, old_std, _ = col.collect()
    clock = [0, 8, 1, 9, 2, 5, 3, 6]
    assert calls == [(False, clock[i:i+2]) for i in range(0, 8, 2)]
    assert torch.equal(batch["ref_root_z"], original_z[clock])
    assert col.buf["ref_root_z"].shape == (4, 2, 1)
    env.f.fill_(11)
    env.motion.root_p[:, 2] = 99  # updates must neither re-query a reference nor inspect the env clock
    calls.clear()
    shuffle = [7, 0, 5, 1, 3, 2, 6, 4]
    monkeypatch.setattr(torch, "randperm", lambda n, **kw: torch.tensor(shuffle, **kw))
    opts = (torch.optim.SGD([*actor.parameters(), std], lr=.001), torch.optim.SGD(critic.parameters(), lr=.001))
    metrics = PPO.optimize(actor, critic, std, opts, batch, adv, target, old_std, args, True)
    expected = [clock[i] for i in shuffle]
    assert calls == [(True, expected[:3]), (True, expected[3:6]), (True, expected[6:]), (False, expected)]
    assert torch.isfinite(metrics).all()


@pytest.mark.parametrize("history,phase", [(10, None), (20, None), (10, VERSION)])
def test_original_export_abis_unchanged(tmp_path, d2_tensor_api, history, phase):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    a = dict(ACTOR_ARGS, hist=history)
    if phase:
        a[S.PHASE_ARG] = phase
    ckpt, graph = tmp_path / "original.pt", tmp_path / "original.onnx"
    torch.save(dict(args=a, pi=E.new_actor(a).state_dict()), ckpt)
    E.export(ckpt, graph)
    sess = P.session(graph)
    assert [(x.name, x.shape, x.type) for x in sess.get_inputs()] == [
        ("obs_history", [1, history, 99], "tensor(float)"), ("goal", [1, 730], "tensor(float)")]
    meta = sess.get_modelmeta().custom_metadata_map
    assert meta["abi"] == S.HISTORY_ABIS[history] and S.PHASE_ARG not in meta
    with pytest.raises(ValueError, match="invalid ONNX ABI"):
        P.session(graph, ground_height_phase=True)


def test_tagged_checkpoint_export_fixed_replay_and_parity(tmp_path, d2_tensor_api):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    parent = E.new_actor(ACTOR_ARGS).eval()
    vanilla, ckpt, graph = (tmp_path / f for f in ("vanilla.pt", "ground.pt", "ground.onnx"))
    torch.save(dict(args=ACTOR_ARGS, pi=parent.state_dict(), iteration=5, sim_steps=200), vanilla)
    ppo = ["--input-ckpt", str(vanilla), "--out", str(ckpt), "--motion-dir", str(tmp_path),
           "--device", "cpu", "--iterations", "0"]
    PPO.main(ppo + [S.GROUND_FLAG])
    assert torch.load(ckpt, weights_only=False)["args"][S.PHASE_ARG] == S.GROUND_PHASE
    with pytest.raises(ValueError, match="unsupported reference contact phase"):
        E.new_actor(dict(ACTOR_ARGS, hist=20, **{S.PHASE_ARG: S.GROUND_PHASE}))
    with pytest.raises(ValueError, match="cannot switch reference contact phase"):
        PPO.main(["--input-ckpt", str(ckpt), "--out", str(tmp_path / "proxy.pt"), *ppo[4:],
                  "--reference-contact-phase"])
    actor, iteration = E.load_actor(ckpt, expected_history=10, ground_height_phase=True)
    assert iteration == 5 and isinstance(actor, GroundHeightActor)
    assert all(not p.requires_grad for p in actor.parent.parameters())
    assert len(inspect.signature(actor.forward).parameters) == 3
    obs = torch.randn(2, S.H, S.O)
    goal = torch.zeros(2, S.K, 73)
    goal[..., 3] = goal[..., 6] = 1
    goal = goal.flatten(1)
    z = torch.tensor([[.60], [.72]])
    assert torch.equal(actor(obs, goal, z), parent(obs, goal))
    actor(obs, goal, z).sum().backward()
    assert actor.residual[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in actor.parent.parameters())
    with torch.no_grad():
        actor.residual[0].weight.zero_()
        actor.residual[0].bias.zero_()
        actor.residual[0].weight[0, 2] = 1.  # first horizon flight channel
        actor.residual[-1].weight[0, 0] = .15
        correction = actor(obs, goal, z) - parent(obs, goal)
        assert correction[1, 0] - correction[0, 0] > .1
    obj = torch.load(ckpt, weights_only=False)
    obj["pi"] = actor.state_dict()
    torch.save(obj, ckpt)
    E.export(ckpt, graph)
    with pytest.raises(ValueError, match="invalid ONNX ABI"):
        P.session(graph)  # live and command use this loader with no opt-in
    with pytest.raises(ValueError, match="invalid ONNX ABI"):
        P.session(graph, legacy=True)
    with pytest.raises(ValueError, match="fixed H10 replay"):
        R.replay(None, None, [], [], {}, frame_source=lambda f: None, frames_total=1, ground_height_phase=True)
    sess = P.session(graph, ground_height_phase=True)
    assert [(i.name, i.shape, i.type) for i in sess.get_inputs()] == [
        ("obs_history", [1, 10, 99], "tensor(float)"), ("goal", [1, 730], "tensor(float)"),
        ("ref_root_z", [1, 1], "tensor(float)")]
    ort = P.onnx_policy(sess, ground_height_phase=True)
    with torch.no_grad():
        for h in z.split(1):
            np.testing.assert_allclose(ort(obs[:1].numpy(), goal[:1].numpy(), h.numpy()),
                                       actor(obs[:1], goal[:1], h).numpy(), atol=2e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="checkpoint hash"):
        P.torch_policy(vanilla, expected_history=10, ground_height_phase=True, session=sess)
    with pytest.raises(ValueError, match="checkpoint ground-height phase tag"):
        E.load_actor(vanilla, ground_height_phase=True)
    for bad_metadata in ("abi", S.PHASE_ARG, "checkpoint_sha256"):
        bad = tmp_path / "bad.onnx"
        model = onnx.load(graph)
        meta = {p.key: p.value for p in model.metadata_props if p.key != bad_metadata}
        onnx.helper.set_model_props(model, meta)
        onnx.save(model, bad)
        with pytest.raises(ValueError, match=bad_metadata):
            P.session(bad, ground_height_phase=True)
    model = onnx.load(graph)
    model.graph.input[2].type.tensor_type.shape.dim[1].dim_value = 2
    onnx.save(model, bad)
    with pytest.raises(ValueError, match="invalid ONNX ABI"):
        P.session(bad, ground_height_phase=True)

    ref, trace, report = (tmp_path / f for f in ("ref.npz", "trace.npz", "sim.json"))
    exact = write_ref(ref)
    run = ["--ref-npz", str(ref), "--onnx", str(graph), "--out", str(trace), "--json", str(report), "--ckpt", str(ckpt)]
    assert R.main(run) == 1 and json.loads(report.read_text())["frames_played"] == 0
    assert R.main(run + [S.GROUND_FLAG]) == 0
    result = json.loads(report.read_text())
    assert result["complete"] and result["parity"]["passed"] and result[S.PHASE_ARG] == S.GROUND_PHASE
    with np.load(trace) as x:
        fields = dict(x)
    assert len(fields["sub_step"]) == (len(exact) - 1) * S.SUBSTEPS
    assert fields["ref_root_z"].dtype == np.float32 and fields["ref_root_z"].shape == (len(exact), 1)
    np.testing.assert_array_equal(fields["ref_root_z"][:, 0], exact)
    d, _ = S.load_reference(ref)
    np.testing.assert_array_equal(fields["goal"], np.stack([S.goal_at(d, f) for f in range(len(exact))]))
    parity = ["--onnx", str(graph), "--ckpt", str(ckpt), "--trace", str(trace), S.GROUND_FLAG]
    assert P.main(parity) == 0
    for invalid in (fields["ref_root_z"].astype(np.float64), fields["ref_root_z"][:-1],
                    np.full_like(fields["ref_root_z"], np.nan), None):
        if invalid is None:
            del fields["ref_root_z"]
        else:
            fields["ref_root_z"] = invalid
        np.savez(trace, **fields)
        assert P.main(parity) == 1
    write_ref(ref, fps=25)
    assert R.main(run + [S.GROUND_FLAG]) == 1
    assert "native 50 Hz" in json.loads(report.read_text())["error"]["message"]


def test_suite_flag_forwarded_only_to_unprojected_fixed_replay(tmp_path, monkeypatch):
    ref = tmp_path / "ref.npz"
    write_ref(ref)
    monkeypatch.setattr(suite, "official", lambda _: [("one", "run", False, ref)])
    monkeypatch.setattr(suite, "representatives", lambda _: [])
    monkeypatch.setattr(suite, "SUITE_ROWS", 1)
    calls = []

    def run(cmd, **kwargs):
        calls.append(Path(cmd[1]).name)
        if calls[-1] == "f1_unified_run.py":
            assert S.GROUND_FLAG in cmd and "--project-ankle-target" not in cmd
            assert cmd[cmd.index("--ref-npz") + 1] == str(ref)
            Path(cmd[cmd.index("--json") + 1]).touch()
            Path(cmd[cmd.index("--out") + 1]).with_name("trace_motion.npz").touch()
        else:
            assert S.GROUND_FLAG not in cmd and cmd[cmd.index("--reference") + 1] == str(ref)
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(dict(gates={}, pose_gates_pass=True,
                sim=dict(ankle=dict(violating_substeps=0, initial_min_margin_rad=.1), parity=dict(passed=True)))))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(suite.subprocess, "run", run)
    args = ["--prepared", str(tmp_path), "--out", str(tmp_path / "out"), "--onnx", "x.onnx", "--ckpt", "x.pt"]
    assert suite.main(args + [S.GROUND_FLAG]) == 0
    assert calls == ["f1_unified_run.py", "f1_unified_fixed_gates.py"]
    with pytest.raises(SystemExit) as exc:
        suite.main(args + [S.GROUND_FLAG, "--project-ankle-target"])
    assert exc.value.code == 2
