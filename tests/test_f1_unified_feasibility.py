"""Physical controls for the local force-fit probe (no actor, rollout, or GPU)."""
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_unified_feasibility as F


@pytest.fixture(scope="module")
def d2():
    return F.build_model(), F.S.tables()[0]


def fixed_pose(model, names):
    q = np.tile(model.qpos0, (5, 1))
    for name in names:
        j = model.joint(name)
        q[:, j.qposadr[0]] = np.clip(0., j.range[0] + .01, j.range[1] - .01)
    return q


def test_flight_no_hidden_assist(d2):
    model, names = d2
    q = fixed_pose(model, names)
    q[:, 2] = 2.
    hover = F.diagnose(model, q, names, .01)
    assert (hover["phase"] == "flight").all()
    assert hover["geometric_flight_3cm"].all()
    np.testing.assert_array_equal(hover["corner_force_N"], 0.)
    np.testing.assert_allclose(hover["residual"][:, 2], hover["body_weight_N"], atol=1e-9)
    np.testing.assert_allclose(hover["residual"][:, :6], hover["base_only_residual"], atol=1e-9)
    t = np.arange(len(q)) * F.S.DT
    q[:, 2] += .5 * model.opt.gravity[2] * t**2
    ballistic = F.diagnose(model, q, names, .01)
    np.testing.assert_allclose(ballistic["demand"], 0., atol=1e-8)
    np.testing.assert_allclose(ballistic["residual"], 0., atol=1e-8)


def test_stance_contact_and_friction(d2):
    model, names = d2
    q = fixed_pose(model, names)
    data = mj.MjData(model)
    data.qpos[:] = q[0]
    mj.mj_kinematics(model, data)
    ids = [model.geom(f"{s}_ankle_roll_sphere{i}").id for s in F.SIDES for i in range(4)]
    z = data.geom_xpos[ids, 2] - model.geom_size[ids, 0]
    q[:, 2] -= z.min()
    standing = F.diagnose(model, q, names, .01)
    assert (standing["phase"] == "double_stance").all()
    np.testing.assert_allclose(standing["residual"], 0., atol=1e-6)
    np.testing.assert_allclose(standing["corner_force_N"].sum(axis=1)[:, 2], standing["body_weight_N"], atol=1e-6)

    # Keep the same foot heights but demand horizontal acceleration on frictionless ground.
    q[:, 0] += 1.5 * (np.arange(len(q)) * F.S.DT) ** 2
    sliding = F.diagnose(model, q, names, .01, friction=0.)
    np.testing.assert_array_equal(sliding["corner_force_N"][..., :2], 0.)
    assert (sliding["base_only_residual"][:, 0] > 0.2 * standing["body_weight_N"]).all()


def test_quaternion_sign_and_centered_tangent(d2):
    model, names = d2
    q = fixed_pose(model, names)
    start = q[0].copy()
    mj.mju_axisAngle2Quat(start[3:7], np.array([0., 0., 1.]), 1.0)
    expected_v = np.zeros(model.nv)
    expected_v[:6] = [1., -.2, .3, .4, .5, -.6]
    for f in range(len(q)):
        q[f] = start
        mj.mj_integratePos(model, q[f], expected_v, f * F.S.DT)
    q[::2, 3:7] *= -1
    v, a = F.centered_differences(model, q, F.S.DT)
    np.testing.assert_allclose(v, np.tile(expected_v, (len(v), 1)), atol=1e-11)
    np.testing.assert_allclose(a, 0., atol=1e-10)


def test_bound_and_diamond_check(d2):
    model, names = d2
    q = fixed_pose(model, names)
    q[:, 2] = 2.
    p, r = [model.joint(f"left_ankle_{axis}_joint").qposadr[0] for axis in ("pitch", "roll")]
    q[:, [p, r]] = [.50, .30]  # scalar joints inside, diamond sum outside
    wrist = model.joint("left_wrist_pitch_joint").qposadr[0]
    q[:, wrist] = [.39, -.39, .39, -.39, .39]
    trace = F.diagnose(model, q, names, .01)
    assert (trace["joint_margin_rad"] > 0.).all()
    np.testing.assert_allclose(trace["tendon_margin_rad"][:, 0], -.114, atol=1e-12)
    assert (trace["limit_reaction_Nm"][:, len(names)] <= 0).all()
    idx = names.index("left_wrist_pitch_joint")
    np.testing.assert_allclose(abs(trace["actuator_torque_Nm"][:, idx]), trace["torque_hi_Nm"][idx])
    assert (abs(trace["residual"][:, trace["joint_dof_idx"][idx]]) > .1).all()


def test_pinned_ref6_cli(tmp_path):
    out, report = tmp_path / "raw.npz", tmp_path / "report.json"
    assert F.main(["--out", str(out), "--json", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result["sha256"] == dict(reference=F.REF6_SHA, xml=F.S.XML_SHA)
    assert result["excluded_endpoint_frames"] == [0, 1015]
    assert sum(x["frames"] for x in result["by_phase"].values()) == 1014
    assert any(x["frames"] for name, x in result["by_phase"].items() if name != "flight")
    assert any("not closed-loop" in x for x in result["limitations"])
    with np.load(out, allow_pickle=False) as x:
        np.testing.assert_array_equal(x["frame"], np.arange(1, 1015))
        for v in ("residual", "base_only_residual", "demand"):
            assert np.isfinite(x[v]).all()
        force, avail, tau = x["corner_force_N"], x["corner_available"], x["actuator_torque_Nm"]
        assert (force[..., 2] >= 0.).all()
        assert (abs(force[..., :2]).sum(axis=-1) <= x["friction"] * force[..., 2] + 1e-9).all()
        np.testing.assert_array_equal(force[~avail], 0.)
        np.testing.assert_allclose(x["residual"][:, :3], x["demand"][:, :3] - force.sum(axis=1), atol=1e-8)
        pose = x["qpos"]
        moment_world = np.cross(x["corner_xyz_m"] - pose[:, None, :3], force).sum(axis=1)
        rotation = np.empty((len(pose), 9))
        for r, quat in zip(rotation, pose[:, 3:7]):
            mj.mju_quat2Mat(r, quat)
        moment_local = np.einsum("nij,ni->nj", rotation.reshape(-1, 3, 3), moment_world)
        np.testing.assert_allclose(x["residual"][:, 3:6], x["demand"][:, 3:6] - moment_local, atol=1e-8)
        assert (tau >= x["torque_lo_Nm"] - 1e-9).all()
        assert (tau <= x["torque_hi_Nm"] + 1e-9).all()
        # Adding joint requirements can only increase the best weighted root mismatch.
        scale = x["residual_scale"][:6]
        assert (np.linalg.norm(x["base_only_residual"] / scale, axis=1)
                <= np.linalg.norm(x["residual"][:, :6] / scale, axis=1) + 1e-7).all()


def test_reference_and_output_validation(d2, tmp_path):
    model, names = d2
    ref = tmp_path / "input.npz"
    np.savez(ref, fps=60)
    with pytest.raises(ValueError, match="native 50 Hz"):
        F.load_qpos(ref, model, names)
    with pytest.raises(SystemExit) as exc:
        F.main(["--ref-npz", str(ref), "--out", str(ref), "--json", str(tmp_path / "summary.json")])
    assert exc.value.code == 2
    assert not (tmp_path / "summary.json").exists()
