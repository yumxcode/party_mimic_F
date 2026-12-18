"""D2 fixed runner regression tests; the trained weights are not required."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_unified_export as E
import f1_unified_parity as P
import f1_unified_run as R
import f1_unified_stack as S


def motion(path, n=252, z=.65, fps=50):
    names, bodies, _, q0, _ = S.tables()
    p = np.zeros((n, 1, 3), np.float32)
    p[:, 0, 0] = np.arange(n) / 1000
    p[:, 0, 2] = z
    q = np.tile(q0.astype(np.float32), (n, 1))
    q[:, -1] = 0.001 * np.arange(n)
    np.savez(path, fps=fps, joint_names=names, body_names=bodies[:1], joint_pos=q,
             body_pos_w=p, body_quat_w=np.tile([1., 0., 0., 0.], (n, 1, 1)))


def test_50hz_endpoint_and_d2_goal(tmp_path):
    path = tmp_path / "ref.npz"
    motion(path)
    d, info = S.load_reference(path)
    assert info["frames_total"] == 252  # legacy resampling can drop this endpoint
    g0 = S.goal_at(d, 0).reshape(10, 73)
    np.testing.assert_allclose(g0[:, 0], np.arange(1, 11) / 1000, atol=1e-7)
    np.testing.assert_allclose(g0[:, 9], .05, atol=1e-7)
    np.testing.assert_array_equal(g0[:, 15:44], d["q"][1:11])
    g = S.goal_at(d, 251).reshape(10, 73)
    np.testing.assert_array_equal(g[:, :3], np.zeros((10, 3)))
    np.testing.assert_array_equal(g[:, 15:44], np.tile(d["q"][-1], (10, 1)))
    np.testing.assert_allclose(g[:, -1], .005, atol=1e-7)  # clamp index, not velocity
    motion(path, n=7, fps=30)
    d, info = S.load_reference(path)
    assert info["frames_total"] == 11
    np.testing.assert_allclose(d["root_p"][-1, 0], .006)


def test_tilt_changes_existing_channels_only():
    z, I, prev = np.zeros(29), np.eye(3), np.arange(29)
    omega, bias = np.array([0., 1., 0.]), np.array([.1, .2, .3])
    tilt = S.tilt_matrix(.1, 0.)
    o = S.observation(z, z, omega, I, I, prev, z, tilt, bias)
    assert o.shape == (99,) and o.dtype == np.float32
    np.testing.assert_allclose(o[58:61], [0.1, np.cos(.1)+.2, -np.sin(.1)+.3])
    np.testing.assert_allclose(o[61:64], [0., -np.sin(.1), -np.cos(.1)])
    np.testing.assert_array_equal(o[64:93], prev)
    np.testing.assert_allclose(o[93:], [1., 0., 0., np.cos(.1), 0., -np.sin(.1)])


def test_root_velocity_is_rotated_into_body_not_world(tmp_path):
    path = tmp_path / "ref.npz"
    motion(path, n=2)
    with np.load(path) as x:
        fields = dict(x)
    fields["body_quat_w"][:] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
    np.savez(path, **fields)
    d, _ = S.load_reference(path)
    np.testing.assert_allclose(d["root_v_local"][0], [0, -.05, 0], atol=1e-7)


def test_parity_reports_late_mismatch_and_rejects_nan():
    train = np.zeros((5, 29), dtype=np.float32)
    act = train.copy()
    act[-1, 28] = 0.01
    r = P.compare(act, train)
    assert not r["passed"] and r["first_frame_joint"] == [4, 28] and r["mismatches"] == 1
    act[-1, 28] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        P.compare(act, train)


def fixture_onnx(path):
    onnx = pytest.importorskip("onnx")
    h, t = onnx.helper, onnx.TensorProto.FLOAT
    # Tiny actor: use both real inputs, but output only a small controlled action.
    obs = h.make_tensor_value_info("obs_history", t, [1, S.H, S.O])
    goal = h.make_tensor_value_info("goal", t, [1, S.G])
    actions = h.make_tensor_value_info("actions", t, [1, S.J])
    graph = h.make_graph([h.make_node("Flatten", ["obs_history"], ["history"]),
                          h.make_node("MatMul", ["history", "W"], ["a"]),
                          h.make_node("MatMul", ["goal", "U"], ["b"]),
                          h.make_node("Add", ["a", "b"], ["actions"])], "fixture", [obs, goal], [actions],
                         [onnx.numpy_helper.from_array(np.eye(S.H * S.O, S.J, dtype=np.float32) * .01, "W"),
                          onnx.numpy_helper.from_array(np.eye(S.G, S.J, dtype=np.float32) * .01, "U")])
    model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 18)])
    h.set_model_props(model, S.metadata())
    onnx.save(model, path)


def test_cpu_cli_full_fall_and_legacy_io(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    model, ref, out, js = [tmp_path / f for f in ("actor.onnx", "ref.npz", "trace.npz", "trace.json")]
    fixture_onnx(model)
    motion(ref, n=14, z=.24)
    args = ["--onnx", str(model), "--ref-npz", str(ref), "--out", str(out), "--json", str(js)]
    assert R.main(args) == 0
    report = json.loads(js.read_text())
    assert report["complete"] and not report["success"] and report["fell_at"] == 0
    with np.load(out) as trace, np.load(tmp_path / "trace_motion.npz") as mot:
        np.testing.assert_array_equal(trace["frames"], np.arange(14))
        np.testing.assert_allclose(trace["time"], np.arange(14) / 50)
        assert trace["actions"].shape == (14, 29) and trace["obs_history"].shape == (14, 10, 99)
        np.testing.assert_array_equal(trace["obs_history"][1:, -1, 64:93], trace["actions"][:-1])
        np.testing.assert_array_equal(trace["obs_history"][0, :, 64:93], 0)
        assert trace["ref_p"].shape == (14, 14, 3) and mot["joint_pos"].shape == (14, 29)
        assert trace["sub_ankle_margin"].shape == (52, 4)
        np.testing.assert_allclose(trace["sub_time"], np.arange(1, 53) / 200)
        value = trace["sub_ankle_value"]
        np.testing.assert_allclose(trace["sub_ankle_margin"], np.minimum(value + .55, .59 - value))
        np.testing.assert_allclose(trace["sub_ankle_margin"][3::4], trace["ankle_margin"][1:])


def test_failure_writes_json(tmp_path):
    out = tmp_path / "bad.json"
    assert R.main(["--onnx", str(tmp_path / "actor.onnx"), "--ref-npz", str(tmp_path / "missing.npz"),
                   "--out", str(tmp_path / "bad.npz"), "--json", str(out)]) == 1
    assert json.loads(out.read_text())["error"]["stage"] == "setup"


def test_original_d2_abi(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    artifact = S.D2 / "final/12000.onnx"
    if not artifact.is_file():
        pytest.skip("old D2 artifact unavailable")
    # Test-only fixture: take the old actor subgraph unchanged to exercise the real
    # weights without a checkpoint. This is not the production export path.
    model = onnx.shape_inference.infer_shapes(onnx.load(artifact))
    a, b, c = "/Unsqueeze_18_output_0", "/Reshape_10_output_0", "/pi/Add_output_0"
    m = onnx.utils.Extractor(model).extract_model([a, b], [c])
    rename = {a: "obs_history", b: "goal", c: "actions"}
    for value in (*m.graph.input, *m.graph.output, *m.graph.value_info):
        value.name = rename.get(value.name, value.name)
    for node in m.graph.node:
        for seq in (node.input, node.output):
            for i, s in enumerate(seq):
                seq[i] = rename.get(s, s)
    onnx.helper.set_model_props(m, S.metadata())
    actor, trace, js = (tmp_path / f for f in ("d2.onnx", "trace.npz", "trace.json"))
    onnx.save(m, actor)
    assert R.main(["--onnx", str(actor), "--legacy-onnx", str(artifact),
                   "--ref-npz", str(S.D2 / "final/charleston.npz"), "--out", str(trace), "--json", str(js)]) == 0
    r = json.loads(js.read_text())
    assert r["frames_total"] == r["frames_played"] == 1016 and r["ankle"]["substeps"] == 4060
    assert r["legacy_audit"]["interior"]["passed"]


def test_export_and_actual_checkpoint_actor_parity(tmp_path):
    torch = pytest.importorskip("torch")
    for module in ("mjlab", "mujoco", "onnx", "onnxruntime"):
        pytest.importorskip(module)
    args = dict(robot="f1", interface="joint", hist=10, goal_frames=10, enc_hidden="16,12", dec_hidden="12,8",
                pi_ref_skip=True)
    torch.manual_seed(42)
    actor = E.new_actor(args)
    with torch.no_grad():
        actor.obs_norm.mean.fill_(.2)
        actor.goal_norm.mean.fill_(.3)
    ckpt, model, ref, out, js = [tmp_path / f for f in ("actor.pt", "actor.onnx", "ref.npz", "trace.npz", "trace.json")]
    torch.save(dict(args=args, pi=actor.state_dict(), iteration=1), ckpt)
    E.export(ckpt, model)
    motion(ref, n=16)
    assert R.main(["--onnx", str(model), "--ref-npz", str(ref), "--out", str(out), "--json", str(js),
                   "--ckpt", str(ckpt), "--tilt-deg", "1", "-.5"]) == 0
    report = json.loads(js.read_text())
    assert report["parity"]["passed"] and report["parity"]["frames"] == 16

