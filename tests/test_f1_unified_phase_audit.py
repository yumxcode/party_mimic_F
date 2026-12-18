"""Phase diagnostics on synthetic saved traces, not performance claims."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_unified_phase_audit as A


def trajectory(n=48):
    h = np.full((n, 2), .07)
    h[2:14, 0] = h[28:42, 0] = h[16:26, 1] = .01
    h[19, 0] = .17
    rollout = np.full_like(h, .06)
    rollout[4:17, 0] = rollout[30:44, 0] = rollout[18:25, 1] = .01
    rollout[22, 0] = .11
    root = np.column_stack((np.arange(n) * .02, np.zeros(n), .8 + .001 * np.arange(n)**2))
    rfoot = np.zeros((n, 2, 3))
    rfoot[..., 2] = h + .0357
    foot = rfoot.copy()
    foot[..., 2] = rollout + .0357
    foot[..., 0] = np.arange(n)[:, None] * .01
    rotations = np.broadcast_to(np.eye(3), (n, 2, 3, 3)).copy()
    first_sub_margin = np.full(((n-1)*4, 4), .1)
    first_sub_margin[12*4+1, [0, 3]] = [-.0001, -.002]
    return dict(time=np.arange(n) / 50, root_pos=root, ref_root_pos=root.copy(), foot=foot, ref_foot=rfoot,
                foot_R=rotations, ref_foot_R=rotations.copy(), force_l=np.where(rollout[:, 0] < .03, 100., 0.),
                force_r=np.zeros(n), sub_frame=np.repeat(np.arange(1, n), 4),
                sub_step=np.tile(np.arange(1, 5), n-1), sub_time=np.arange(1, 4*(n-1)+1) / 200,
                ankle_margin=np.full((n, 4), .1), sub_ankle_margin=first_sub_margin,
                sub_ankle_value=.59 - first_sub_margin,
                target_ankle_margin=np.full((n, 4), .1), reference_ankle_margin=np.full((n, 4), .1))


def write_fixture(tmp_path):
    t = trajectory()
    n = len(t["time"])
    names, tracked, *_ = A.S.tables()
    ref = tmp_path / "ref.npz"
    quat = np.broadcast_to(np.array([1, 0, 0, 0], dtype=np.float32), (n, 4))
    q = np.zeros((n, A.S.J), dtype=np.float32)
    t["ref_root_pos"] = t["ref_root_pos"].astype(np.float32)
    np.savez(ref, fps=50, joint_names=names, body_names=tracked[:1], joint_pos=q,
             body_quat_w=quat[:, None], body_pos_w=t["ref_root_pos"][:, None])
    t.update(q=q, ref_q=q, target_q=q, applied_target_q=q, frames=np.arange(n), fps=50,
             frames_total=n, joint_names=names, tendon_names=A.TENDONS, ref_root_quat=quat)
    sim = dict(project_ankle_target=False, complete=True, success=False, fell_at=43, frames_total=n,
               frames_played=n, source_frames=n, source_fps=50,
               sha256={"reference": A.S.sha256(ref), "xml": A.S.XML_SHA},
               ankle=dict(substeps=(n-1)*4, violating_substeps=1, min_margin_rad=-.002, initial_min_margin_rad=.1))
    trace = tmp_path / "trace.npz"
    sim_path = tmp_path / "sim.json"
    np.savez(trace, **t)
    sim_path.write_text(json.dumps(sim))
    return ref, trace, sim_path, sim, t


def test_run_alignment_later_lower_apex_push_landing_and_load_proxy():
    a = A.audit(trajectory(), "run")
    left = a["reference_clock_by_foot"]["left"]
    swing = left["bounded_swing"][0]["whole"]
    assert (swing["start_frame"], swing["stop_frame_exclusive"]) == (14, 28)
    assert swing["delta_rollout_minus_reference"]["apex_time_ms"] == 60
    assert swing["delta_rollout_minus_reference"]["sole_apex_m"] == pytest.approx(-.06)
    assert swing["reference"]["normal_load_area_proxy_ns"] is None
    assert left["landing_edges"][0]["match"]["load_5n"]["offset_ms"] == 40
    assert left["toe_off_edges"][0]["match"]["geometry"]["offset_ms"] == 60
    assert a["reference_clock_by_foot"]["right"]["landing_edges"][0]["match"]["load_5n"]["frame"] is None
    tail = left["stance"][0]["phases"]["roll_off_push_off"]
    assert (tail["start_frame"], tail["stop_frame_exclusive"]) == (11, 14)
    assert tail["rollout"]["normal_load_area_proxy_ns"] == pytest.approx(4.)  # 100N for two 20ms intervals
    assert tail["rollout"]["root_delta_v_xyz_mps"][2] == pytest.approx(.2)
    assert a["reference_flight_windows"]


def test_w6_and_legacy_flatness_denominators():
    t = trajectory()
    # Foot at bottom height 2.9 cm has corner center at 3.1 cm: W6 but not W7/A4 contact.
    t["foot"][4, 0, 2] = .029 + .0357
    d = A.stream(t)
    assert d["contact"][4, 0] and not d["flat_contact"][4, 0]
    # Nonflat tiptoe sample remains in stance but lies in the heel-strike (trimmed by W7).
    tip = np.deg2rad(20)
    c, s = np.cos(tip), np.sin(tip)
    t["foot_R"][5, 0] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    d = A.stream(t)
    assert A.native(d, "walk")["w6_r6_mid_drift_cm"]["p50"] == pytest.approx(5.)
    w = A.native(d, "walk")["feet"]["left"]
    ch = A.native(d, "ref6")["feet"]["left"]
    assert w["flatness"]["denominator"] == "loaded"
    assert w["flatness"]["nonflat_frames"] == 0
    assert ch["flatness_by_native_stance_phase"]["heel_strike"]["nonflat_frame_indices"] == [5]
    assert sum(p["scored_frames"] for p in ch["flatness_by_native_stance_phase"].values()) == ch["flatness"]["scored_frames"]


def test_first_coupled_violation_distinguishes_clock_and_command():
    t = trajectory()
    t["target_ankle_margin"][12, 0] = -.4
    t["target_ankle_margin"][13, 0] = -.2
    a = A.audit(t, "ref6")["coupled_ankle"]
    f = a["first_violating_substep"]
    assert a["initial_violation"] is None and a["violating_substeps"] == 1
    assert (f["sub_frame_destination"], f["sub_step"], f["phase_clock_frame"]) == (13, 2, 12)
    assert f["time_s"] == pytest.approx(.25)
    assert f["violating_tendons"] == ["left_ankle_sum", "right_ankle_diff"]
    assert f["source_frame_and_applied_command_context"]["raw_pd_target_margin_rad"][0] == -.4
    assert f["destination_frame_context"]["raw_pd_target_margin_rad"][0] == -.2
    assert f["value_rad"][3] == pytest.approx(.592)
    gait = f["source_frame_and_applied_command_context"]["gait"]
    assert gait["reference"]["feet"]["left"]["phase"] == "roll_off_push_off"
    assert gait["rollout"]["load_support_5n"] == ["left"]
    t["sub_ankle_margin"][:] = .1
    t["ankle_margin"][0, 0] = -.01
    a = A.audit(t, "ref6")["coupled_ankle"]
    assert a["initial_violation"]["frame"] == 0 and a["first_violating_substep"] is None


def test_cli_saved_trace_is_reproducible_and_gates_untouched(tmp_path):
    ref, trace, sim_path, sim, _ = write_fixture(tmp_path)
    gate_path = tmp_path / "gates.json"
    gate_path.write_text(json.dumps(dict(sim=sim, gates={"R9": False, "R4": None})))
    cmd = ["--mode", "run", "--trace", str(trace), "--sim", str(sim_path), "--reference", str(ref),
           "--gates", str(gate_path), "--expected-reference-sha256", A.S.sha256(ref)]
    out, again = tmp_path / "result.json", tmp_path / "again.json"
    assert A.main(cmd + ["--out", str(out)]) == A.main(cmd + ["--out", str(again)]) == 0
    assert out.read_bytes() == again.read_bytes()
    x = json.loads(out.read_text())
    assert x["frozen_gates"] == {"R9": False, "R4": None}
    assert x["fell_at"] == 43 and x["trace_sha256"] == A.S.sha256(trace) and x["diagnostic_only"]
    with pytest.raises(SystemExit):
        A.main(cmd + ["--out", str(trace)])
    assert x["trace_sha256"] == A.S.sha256(trace)


def test_provenance_rejects_substitutions_and_corrupt_timeline(tmp_path):
    ref, trace, _, sim, t = write_fixture(tmp_path)
    with pytest.raises(ValueError, match="SHA256"):
        A.checked_inputs(trace, ref, sim, "ref6")
    with pytest.raises(ValueError, match="complete raw"):
        A.checked_inputs(trace, ref, sim | {"project_ankle_target": True}, "run")
    t["sub_frame"][0] = 2
    np.savez(trace, **t)
    with pytest.raises(ValueError, match="sub_frame"):
        A.checked_inputs(trace, ref, sim, "run")
    t["sub_frame"][0] = 1
    t["ref_q"] = t["ref_q"].copy()
    t["ref_q"][0, 0] += .001
    np.savez(trace, **t)
    with pytest.raises(ValueError, match="ref_q"):
        A.checked_inputs(trace, ref, sim, "run")
    with ref.open("ab") as f:
        f.write(b"different bytes, even if the samples can still be read")
    with pytest.raises(ValueError, match="SHA256"):
        A.checked_inputs(trace, ref, sim, "run")
