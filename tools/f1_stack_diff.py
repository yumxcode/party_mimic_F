#!/usr/bin/env python3
"""Diff the compiled F1 MuJoCo model of the CPU sim2sim replay (tools/f1_sim2sim.build_model) against the model
PartyMimic trains in (mjlab Scene -> Simulation, eval_mode). Nominal rollouts of the two stacks agree to a few mm, but
their response to persistent observation perturbations does not (docs/sim2sim_report_fix2.md), so every compiled
quantity that can move a contact or an actuator is listed when it differs. Objects are matched by name.

usage (inside the PartyMimic checkout, ucloud):
  PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 MUJOCO_GL=disable PYTHONPATH=src \
      .venv/bin/python /workspace/party_mimic_F/tools/f1_stack_diff.py [--out diff.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, "/workspace/party_mimic_F/tools")
import f1_sim2sim as S  # noqa: E402

from partymimic.dr import XiLayout  # noqa: E402
from partymimic.env import TrackingSim, make_sim  # noqa: E402
from partymimic.kinematics import Kinematics  # noqa: E402
from partymimic.mdp import MDP  # noqa: E402
from partymimic.motion import MotionLib  # noqa: E402
from partymimic.robot import get_robot  # noqa: E402

B, G, J, A = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
args = ap.parse_args()

# ---- CPU replay model (tools/f1_sim2real_metrics.py) ----
tables = S.f1_tables()
names = list(tables["F1_JOINT_NAMES"])
g = [S.gains(tables, n) for n in names]
kp, kd, effort, armature = [x[0] for x in g], [x[1] for x in g], [x[2] for x in g], [x[3] for x in g]
cpu = S.build_model(S.REPO / "assets/f1/f1_party.xml", names, kp, kd, effort, armature)
S.apply_mujoco_cfg(cpu)

# ---- native model (training stack) ----
dev = "cuda:0"
robot = get_robot("f1")
kin = Kinematics(robot, dev)
motion = MotionLib(["/workspace/party_mimic_F/data/testsets/f1_deploy_select/dance2_subject4_6300_6450.npz"], kin, dev, robot.load_motion)
layout = XiLayout(robot, dev)
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, xi_layout=layout)
env = TrackingSim(make_sim(robot), 1, robot, motion, mdp, dev, eval_mode=True, randomize=False)
nat = env.sim.mj_model
print(f"CPU model: nbody {cpu.nbody} ngeom {cpu.ngeom} njnt {cpu.njnt} nu {cpu.nu} nv {cpu.nv} | "
      f"native: nbody {nat.nbody} ngeom {nat.ngeom} njnt {nat.njnt} nu {nat.nu} nv {nat.nv} | "
      f"mujoco {mujoco.__version__}", flush=True)

COUNT = {B: "nbody", G: "ngeom", J: "njnt", A: "nu"}
LABEL = {B: "body", G: "geom", J: "joint", A: "actuator"}


def pairs(objtype):
    nm = lambda s: s.split("/")[-1].removeprefix("motor_")  # noqa: E731  (mjlab: "robot/<name>", actuator "<joint>"; CPU: "motor_<joint>")
    a = {nm(mujoco.mj_id2name(cpu, objtype, i)): i for i in range(getattr(cpu, COUNT[objtype]))}
    b = {nm(mujoco.mj_id2name(nat, objtype, i)): i for i in range(getattr(nat, COUNT[objtype]))}
    common = sorted(set(a) & set(b))
    ia = np.array([a[k] for k in common], int)
    ib = np.array([b[k] for k in common], int)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        print(f"{LABEL[objtype]}s only in CPU: {only_a} | only in native: {only_b}", flush=True)
    return common, ia, ib


diffs = []


def cmp(item, x, y, tol=1e-6):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape:
        diffs.append(dict(item=item, cpu=np.round(x, 8).tolist(), native=np.round(y, 8).tolist(), note="shape"))
        return
    bad = np.abs(x - y) > tol * np.maximum(1.0, np.abs(x))
    if bad.any():
        diffs.append(dict(item=item, cpu=np.round(x, 8).tolist(), native=np.round(y, 8).tolist(), max_abs_diff=float(np.abs(x - y).max())))


# order of the robot chain (index-based fields are not comparable)
jb, jg, jj, ja = pairs(B), pairs(G), pairs(J), pairs(A)
for fld in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "body_jntnum", "body_dofnum",
            "body_contype", "body_conaffinity", "body_gravcomp"):
    for name, i, k in zip(jb[0], jb[1], jb[2]):
        cmp(f"body[{name}].{fld}", getattr(cpu, fld)[i], getattr(nat, fld)[k])
for fld in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity", "geom_condim", "geom_friction",
            "geom_solref", "geom_solimp", "geom_priority", "geom_margin", "geom_gap", "geom_group", "geom_solmix", "geom_fluid"):
    for name, i, k in zip(jg[0], jg[1], jg[2]):
        cmp(f"geom[{name}].{fld}", getattr(cpu, fld)[i], getattr(nat, fld)[k])
for fld in ("jnt_type", "jnt_pos", "jnt_axis", "jnt_range", "jnt_limited", "jnt_stiffness", "jnt_solref", "jnt_solimp", "jnt_margin"):
    for name, i, k in zip(jj[0], jj[1], jj[2]):
        cmp(f"joint[{name}].{fld}", getattr(cpu, fld)[i], getattr(nat, fld)[k])
for name, i, k in zip(jj[0], jj[1], jj[2]):
    di, dk = int(cpu.jnt_dofadr[i]), int(nat.jnt_dofadr[k])
    if int(cpu.jnt_type[i]) != int(mujoco.mjtJoint.mjJNT_HINGE):
        continue
    for fld in ("dof_armature", "dof_damping", "dof_frictionloss", "dof_solref", "dof_solimp"):
        cmp(f"dof[{name}].{fld}", getattr(cpu, fld)[di], getattr(nat, fld)[dk])
for fld in ("actuator_gaintype", "actuator_gainprm", "actuator_biastype", "actuator_biasprm", "actuator_forcerange", "actuator_forcelimited",
            "actuator_ctrlrange", "actuator_ctrllimited", "actuator_gear", "actuator_dyntype", "actuator_dynprm", "actuator_trntype",
            "actuator_actlimited", "actuator_actrange"):
    for name, i, k in zip(ja[0], ja[1], ja[2]):
        cmp(f"actuator[{name}].{fld}", getattr(cpu, fld)[i], getattr(nat, fld)[k])
for fld in ("timestep", "integrator", "cone", "solver", "iterations", "ls_iterations", "tolerance", "ls_tolerance", "ccd_iterations", "impratio",
            "noslip_iterations", "noslip_tolerance", "disableflags", "enableflags", "o_margin"):
    cmp(f"option.{fld}", getattr(cpu.opt, fld), getattr(nat.opt, fld), tol=1e-9)
cmp("option.gravity", cpu.opt.gravity, nat.opt.gravity, tol=1e-9)
cmp("option.o_solref", cpu.opt.o_solref, nat.opt.o_solref)
cmp("option.o_solimp", cpu.opt.o_solimp, nat.opt.o_solimp)
# (mjModel has no boundmass / settotalmass fields in mujoco 3.11)
# the same gain / effort / armature are built from f1_constants on both sides; check the armature override too
# root (free-joint) dofs are not covered by the hinge loop above
for fld in ("dof_armature", "dof_damping", "dof_frictionloss", "dof_solref", "dof_solimp", "dof_invweight0", "dof_M0"):
    cmp(f"dof[root].{fld}", getattr(cpu, fld)[:6], getattr(nat, fld)[:6], tol=1e-9)
print("root dofs cpu armature/damping/frictionloss:", cpu.dof_armature[:6].round(6).tolist(), cpu.dof_damping[:6].round(6).tolist(),
      cpu.dof_frictionloss[:6].round(6).tolist(), flush=True)
print("root dofs native armature/damping/frictionloss:", nat.dof_armature[:6].round(6).tolist(), nat.dof_damping[:6].round(6).tolist(),
      nat.dof_frictionloss[:6].round(6).tolist(), flush=True)
print("ctrllimited cpu/native:", int(cpu.actuator_ctrllimited.max()), int(nat.actuator_ctrllimited.max()), flush=True)
print("ground geoms cpu:", [(mujoco.mj_id2name(cpu, G, i), cpu.geom_friction[i].round(4).tolist(), cpu.geom_condim[i], cpu.geom_solref[i].round(4).tolist(),
                                cpu.geom_solimp[i].round(4).tolist(), int(cpu.geom_priority[i])) for i in range(cpu.ngeom) if cpu.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE], flush=True)
print("ground geoms native:", [(mujoco.mj_id2name(nat, G, i), nat.geom_friction[i].round(4).tolist(), nat.geom_condim[i], nat.geom_solref[i].round(4).tolist(),
                                   nat.geom_solimp[i].round(4).tolist(), int(nat.geom_priority[i])) for i in range(nat.ngeom) if nat.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE], flush=True)
cmp("qpos0", cpu.qpos0, nat.qpos0)
cmp("qpos_spring", cpu.qpos_spring, nat.qpos_spring)
# does qpos0 explain the root dof_invweight0 difference? recompute the CPU constants at the native qpos0
import copy  # noqa: E402
probe = copy.deepcopy(cpu)
pdata = mujoco.MjData(probe)
pdata.qpos[:] = nat.qpos0
mujoco.mj_setConst(probe, pdata)
print("CPU constants recomputed at native qpos0: root dof_invweight0", probe.dof_invweight0[:6].round(5).tolist(), flush=True)
print(f"{len(diffs)} differing items", flush=True)
for d in diffs:
    print(json.dumps(d)[:500])
if args.out:
    Path(args.out).write_text(json.dumps(diffs, indent=1))
