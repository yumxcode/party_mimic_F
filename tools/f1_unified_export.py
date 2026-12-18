#!/usr/bin/env python3
"""Export one motion-independent D2 tracker from a trusted training checkpoint."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import f1_unified_stack as S


PHASE_ARG = "reference_contact_phase"


def training_api():
    # Do not accidentally import the root or an installed PartyMimic fork.
    sys.path.insert(0, str(S.PM / "src"))
    os.environ.setdefault("PM_F1_TILT_IN_OBS", "1")
    from partymimic import mdp, networks

    if S.PM not in Path(networks.__file__).resolve().parents:
        raise RuntimeError("partymimic already imported from outside work/d2/pm")
    return mdp, networks


def new_actor(args):
    if (args.get("robot") != "f1" or args.get("interface", "joint") != "joint"
            or args.get("obs_err", "none") != "none"
            or args.get("goal_frames") != S.K or args.get("terrain", False)):
        raise ValueError("checkpoint must be D2 F1 joint / obs_err=none / K=10 / flat terrain")
    history = S.history_length(args.get("hist"))
    phase = args.get(PHASE_ARG)
    if phase is not None:
        from f1_unified_phase import PhaseActor, VERSION

        if phase != VERSION or history != S.H:
            raise ValueError(f"unsupported reference contact phase {phase!r} for H={history}")
    mdp, networks = training_api()

    class RobotTables:
        # policy_kwargs only needs these two lists; use pinned D2 deployment settings,
        # regardless of the caller's PM_F1_ANKLE_SCALE_MULT or DR environment.
        def default_joint_pos_list(self):
            return S.tables()[3].tolist()

        def action_scale_list(self):
            return S.tables()[4].tolist()

    if mdp.obs_dim(S.J, "joint", "none") != S.O:
        raise RuntimeError("D2 training observation ABI changed")
    networks.AMP_DTYPE = None
    widths = lambda key: tuple(map(int, args.get(key, "2048,1024,512,256").split(",")))
    parent = networks.Policy(S.O, S.G, S.J, hist=history, enc_hidden=widths("enc_hidden"),
                             dec_hidden=widths("dec_hidden"), **networks.policy_kwargs(args, RobotTables()))
    return parent if phase is None else PhaseActor(parent)


def load_actor(path, *, expected_history=None):
    import numpy as np
    import torch

    # Training checkpoints are pickle files: never call this with untrusted input.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    history = S.history_length(ck["args"].get("hist"))
    if expected_history is not None and history != expected_history:
        raise ValueError(f"checkpoint history H={history} does not match ONNX history H={expected_history}")
    actor = new_actor(ck["args"]).cpu().float()
    actor.load_state_dict(ck["pi"], strict=True)
    if actor.ref_off is not None:
        _, _, _, q0, scale = S.tables()
        for label, actual, expected in (("ref_q0", actor.ref_q0, q0), ("ref_alpha", actor.ref_alpha, scale)):
            if not np.allclose(actual.numpy(), expected, rtol=1e-6, atol=1e-8):
                raise ValueError(f"checkpoint {label} disagrees with pinned D2 deployment")
    return actor.eval(), ck.get("iteration")


def export(ckpt, out):
    import onnx
    import torch

    actor, iteration = load_actor(ckpt)
    history = actor.hist
    out = Path(out)
    if Path(ckpt).resolve() == out.resolve():
        raise ValueError("output must not overwrite the checkpoint")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "tracker.onnx"
        # Trace only the deterministic actor; normalization and optional phase stay inside the graph.
        with torch.no_grad():
            torch.onnx.export(actor, (torch.zeros(1, history, S.O), torch.zeros(1, S.G)), str(path),
                              input_names=["obs_history", "goal"], output_names=["actions"],
                              opset_version=18, dynamo=False)
        model = onnx.load(path)
        onnx.helper.set_model_props(model, dict(S.metadata(history), checkpoint_sha256=S.sha256(ckpt),
                                                iteration=str(iteration)))
        onnx.checker.check_model(model)
        onnx.save(model, path)
        path.replace(out)
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True, help="trusted D2 training checkpoint (args and pi)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    history = export(args.ckpt, args.out)
    print(f"Wrote {args.out} (obs_history 1x{history}x{S.O}, goal 1x{S.G})")


if __name__ == "__main__":
    main()
