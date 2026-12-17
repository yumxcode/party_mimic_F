#!/usr/bin/env python3
"""Turn a baked-reference PartyMimic ONNX (pm_src/export_onnx.py: policy + one motion, goal looked up by
``time_step``) into the external-reference variant: same weights, the goal vector becomes a graph input.

    baked:    (obs_history (1,H,O), time_step (1,1)) -> actions + the reference frames f..f+1
    external: (obs_history (1,H,O), goal (1,730))     -> actions

Graph surgery on the baked file (no torch, no PartyMimic import): the Gather that reads the ``goal`` buffer is
removed and its output is wired to the new input; every node only reachable from ``time_step`` or from the
reference outputs is dropped (dead-code elimination from ``actions``), with the initializers they used. The
policy subgraph is untouched, so the two files give bit-identical actions for the same observation history and
goal vector (checked by tools/f1_stream_equiv.py).

Usage: python tools/f1_export_stream_onnx.py --baked eval/<tag>/<clip>.onnx --out eval/<tag>/stream/<tag>_<clip>.stream.onnx
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

POLICY_INPUT = "obs_history"
GOAL_INPUT = "goal"


def export(baked: str, out: str, goal_frames: int | None = None) -> dict:
    m = onnx.load(baked)
    g = m.graph
    meta = {kv.key: kv.value for kv in m.metadata_props}
    inputs = {i.name for i in g.input}
    assert POLICY_INPUT in inputs and "time_step" in inputs, sorted(inputs)
    inits = {t.name: t for t in g.initializer}
    assert "goal" in inits, "baked ONNX has no goal buffer"
    goal_buf = inits["goal"]
    goal_dim = int(goal_buf.dims[1])
    K = goal_frames or int(meta["goal_frames"])
    assert goal_dim == K * 73, (goal_dim, K)

    # the Gather that reads the goal buffer -> its output feeds the policy's goal_norm
    gathers = [n for n in g.node if n.op_type == "Gather" and "goal" in n.input]
    assert len(gathers) == 1, gathers
    gnode = gathers[0]
    goal_wire = gnode.output[0]
    consumers = [n for n in g.node if goal_wire in n.input]
    assert consumers, "goal wire has no consumer"
    # (/pi/goal_norm/Sub and, with the reference-action skip, /pi/Slice_1)

    # rewire: consumers take the new graph input
    nodes = []
    for n in g.node:
        if n is gnode:
            continue
        n2 = copy.deepcopy(n)
        del n2.input[:]
        n2.input.extend([GOAL_INPUT if x == goal_wire else x for x in n.input])
        nodes.append(n2)
    # dead-code elimination from the kept outputs
    keep_out = ["actions"]
    producer = {o: n for n in nodes for o in n.output}
    needed, stack = set(), [o for o in keep_out]
    while stack:
        t = stack.pop()
        if t in needed or t not in producer:
            continue
        needed.add(t)
        stack.extend(i for i in producer[t].input if i)
    kept_nodes = [n for n in nodes if n.output[0] in needed]

    ext_inputs = [i for i in g.input if i.name == POLICY_INPUT]
    ext_inputs.append(helper.make_tensor_value_info(GOAL_INPUT, onnx.TensorProto.FLOAT, [1, goal_dim]))
    used = {i for n in kept_nodes for i in n.input} - {i.name for i in ext_inputs}
    kept_inits = [t for t in g.initializer if t.name in used]
    ext_outputs = [o for o in g.output if o.name in keep_out]
    graph = helper.make_graph(kept_nodes, g.name + "_external_goal", ext_inputs, ext_outputs, kept_inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], producer_name="party_mimic_F")
    model.ir_version = m.ir_version
    new_meta = dict(meta)
    new_meta.update({
        "command_names": "external_goal",
        "reference_interface": "external_goal",
        "goal_dim": str(goal_dim),
        "goal_layout": "K x [dp 3 (yaw frame of current ref frame), rot 6D 6, root_v_local 3, root_w_local 3, q 29, qd*0.1 29]",
        "reference_rate_hz": "50",
        "baked_from": str(Path(baked).name),
    })
    new_meta.pop("motion_num_frames", None)
    for k, v in new_meta.items():
        model.metadata_props.add(key=k, value=v)
    onnx.checker.check_model(model)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out)
    return {"out": out, "goal_dim": goal_dim, "nodes_kept": len(kept_nodes), "nodes_removed": len(g.node) - len(kept_nodes),
            "initializers_kept": len(kept_inits), "initializers_removed": len(g.initializer) - len(kept_inits)}


def self_check(baked: str, ext: str, n_random: int = 256) -> dict:
    """Same weights: actions must be bit-identical for the goal rows of the baked buffer and for random goals."""
    import onnxruntime as ort

    b = onnx.load(baked)
    goal = numpy_helper.to_array(next(t for t in b.graph.initializer if t.name == "goal"))
    H = int(next(kv.value for kv in b.metadata_props if kv.key == "observation_history"))
    sb, se = ort.InferenceSession(baked, providers=["CPUExecutionProvider"]), ort.InferenceSession(ext, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    frames = rng.integers(0, goal.shape[0], n_random)
    err_frames = 0.0
    for f in frames:
        o = rng.normal(size=(1, H, 99)).astype(np.float32) * 2
        a_b = sb.run(None, {"obs_history": o, "time_step": np.array([[float(f)]], np.float32)})[0]
        a_e = se.run(None, {"obs_history": o, "goal": goal[f:f + 1].astype(np.float32)})[0]
        err_frames = max(err_frames, float(np.abs(a_b - a_e).max()))
    o = rng.normal(size=(1, H, 99)).astype(np.float32)
    gm = rng.normal(size=(1, goal.shape[1])).astype(np.float32) * goal.std()
    a_e = se.run(None, {"obs_history": o, "goal": gm})[0]
    return {"max_abs_diff_on_baked_goals": err_frames, "random_goal_action_absmax": float(np.abs(a_e).max()),
            "inputs": [i.name for i in se.get_inputs()], "outputs": [o.name for o in se.get_outputs()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baked", nargs="+", required=True)
    ap.add_argument("--out_dir", default=None, help="write <stem without .onnx>.stream.onnx here (default: <baked dir>/stream)")
    ap.add_argument("--suffix", default=".stream.onnx")
    a = ap.parse_args()
    import json

    for b in a.baked:
        out = (Path(a.out_dir) if a.out_dir else Path(b).parent / "stream") / (Path(b).stem + a.suffix)
        r = export(b, str(out))
        r.update(self_check(b, str(out)))
        print(json.dumps(r))


if __name__ == "__main__":
    main()
