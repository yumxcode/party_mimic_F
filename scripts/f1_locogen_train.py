#!/usr/bin/env python3
"""Train LocoGen (tools/f1_locogen.py) on the per-frame dataset of tools/f1_cmd_dataset.py.

Losses (per frame t, pairs (t, t+1) sampled so the stance term has consecutive frames):
    L = MSE(q) + MSE(z, roll, pitch) + 0.5 MSE(v_yaw) + 0.2 BCE(contact)
        + w_foot  MSE(FK_feet(q_hat) ; FK_feet(q))            feet in the yaw frame, same root rotation
        + w_stance MSE(world velocity of a foot in contact at t and t+1)  with the ground-truth root motion
Inputs: Fourier phase (4 harmonics), cadence, command, mode one-hot. Clip-level 90/10 split for validation.
Saves <out_dir>/locogen_last.pt (weights + normalisation + meta), locogen.onnx (+ .json meta), train_log.json.

Usage (gradmotion, CUDA): gm-run party_mimic_F/scripts/f1_locogen_train.py --dataset work/locogen/dataset_v1.npz --out_dir output/locogen_v1 --steps 20000
       (local CPU smoke test):  python scripts/f1_locogen_train.py --dataset work/locogen/dataset_v1.npz --out_dir work/locogen/smoke --steps 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import f1_locogen as LG  # noqa: E402
from f1_torch_fk import FEET, TorchFK, axis_angle_to_mat  # noqa: E402

DT = 0.02


def quat_to_mat_torch(q):
    q = nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).reshape(-1, 3, 3)


def yaw_mat_torch(R):
    fx, fy = R[:, 0, 0], R[:, 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(-1, 3, 3)


def feet_world(fk, R, q, p=None):
    f = fk.positions(R, q, FEET)
    return f if p is None else f + p[:, None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_foot", type=float, default=5.0)
    ap.add_argument("--w_stance", type=float, default=5.0)
    ap.add_argument("--hidden", default="512,512,512")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (local smoke test)")
    ap.add_argument("--log_every", type=int, default=1000)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    d = np.load(a.dataset)
    meta = json.loads(Path(a.dataset).with_suffix(".json").read_text())
    N = len(d["q"])
    # inputs
    X = np.concatenate((LG.phase_features(d["phase"]), d["step_hz"][:, None].astype(np.float32), d["cmd"].astype(np.float32),
                        np.eye(3, dtype=np.float32)[d["mode"]]), 1)
    Y = np.concatenate((d["q"], d["z"][:, None], d["roll"][:, None], d["pitch"][:, None], d["v"], d["contact"]), 1).astype(np.float32)
    # pairs: consecutive frames of the same clip
    same = (d["clip"][1:] == d["clip"][:-1]) & (d["frame"][1:] == d["frame"][:-1] + 1)
    pairs = np.nonzero(same)[0]
    clips = np.unique(d["clip"])
    val_clips = set(rng.permutation(clips)[: int(len(clips) * a.val_frac)].tolist())
    is_val = np.array([c in val_clips for c in d["clip"]])
    val_pairs = pairs[is_val[pairs]]
    train_pairs = pairs[~is_val[pairs]]
    print(f"dataset {N} frames, {len(clips)} clips, pairs train {len(train_pairs)} val {len(val_pairs)} (val clips {len(val_clips)})", flush=True)
    X_t, Y_t = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)
    R_all = quat_to_mat_torch(torch.tensor(d["root_quat"], dtype=torch.float32, device=dev))
    P_all = torch.tensor(d["root_p"], dtype=torch.float32, device=dev)
    Ry_all = yaw_mat_torch(R_all)
    C_all = torch.tensor(d["contact"], device=dev)
    F_all = torch.tensor(d["frame"], device=dev)
    K_all = torch.tensor(d["clip"], device=dev)
    x_mean, x_std = X_t.mean(0), X_t.std(0).clamp(min=1e-6)
    y_mean, y_std = Y_t.mean(0), Y_t.std(0).clamp(min=1e-6)
    fk = TorchFK(device=a.device)
    net = LG.build_torch_model(tuple(int(h) for h in a.hidden.split(","))).to(dev)
    ema = LG.build_torch_model(tuple(int(h) for h in a.hidden.split(","))).to(dev)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.05)
    bce = nn.BCEWithLogitsLoss()
    NJ = LG.N_J

    def outputs(idx):
        x = (X_t[idx] - x_mean) / x_std
        y = net(x)
        return y_mean + y_std * y

    def losses(idx, model):
        x = (X_t[idx] - x_mean) / x_std
        y = y_mean + y_std * model(x)
        yt = Y_t[idx]
        lq = torch.nn.functional.mse_loss(y[:, :NJ], yt[:, :NJ])
        lroot = torch.nn.functional.mse_loss(y[:, NJ:NJ + 3], yt[:, NJ:NJ + 3])
        lv = torch.nn.functional.mse_loss(y[:, NJ + 3:NJ + 6], yt[:, NJ + 3:NJ + 6])
        lc = bce(y[:, NJ + 6:], yt[:, NJ + 6:])
        qh, qg = y[:, :NJ], yt[:, :NJ]
        fh = feet_world(fk, Ry_all[idx], qh)
        fg = feet_world(fk, Ry_all[idx], qg)
        lfoot = torch.nn.functional.mse_loss(fh, fg)
        # stance foot world velocity over the pair (t, t+1) with the ground-truth root motion
        j = idx + 1
        assert (F_all[idx] + 1 == F_all[j]).all() and (K_all[idx] == K_all[j]).all()
        f0 = feet_world(fk, R_all[idx], qh, P_all[idx])
        f1 = feet_world(fk, R_all[j], y_mean[:NJ] + y_std[:NJ] * model(((X_t[j] - x_mean) / x_std))[:, :NJ], P_all[j])
        stance = (C_all[idx] > 0.5) & (C_all[j] > 0.5)
        lstance = (((f1 - f0) ** 2).sum(-1) * stance).sum() / stance.sum().clamp(min=1)
        total = lq + lroot + 0.5 * lv + 0.2 * lc + a.w_foot * lfoot + a.w_stance * lstance
        return total, {"q": lq.item(), "root": lroot.item(), "v": lv.item(), "contact": lc.item(), "foot": lfoot.item(),
                       "stance": lstance.item(), "total": total.item()}

    log = {"args": vars(a), "train": [], "val": []}
    t0 = time.time()
    tp = torch.tensor(train_pairs, device=dev)
    vp = torch.tensor(val_pairs, device=dev)
    for step in range(1, a.steps + 1):
        idx = tp[torch.randint(len(tp), (a.batch,), device=dev)]
        total, parts = losses(idx, net)
        opt.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            m = 0.999 if step > 1000 else 0.99
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(m).add_(pn, alpha=1 - m)
        if step % a.log_every == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                vparts = {}
                for k in range(0, min(len(vp), 8 * a.batch), a.batch):
                    _, p_ = losses(vp[k:k + a.batch], net)
                    for kk, vv in p_.items():
                        vparts[kk] = vparts.get(kk, 0.0) + vv
                vparts = {k: v / max(1, min(len(vp), 8 * a.batch) // a.batch) for k, v in vparts.items()}
                eparts = {}
                for k in range(0, min(len(vp), 8 * a.batch), a.batch):
                    _, p_ = losses(vp[k:k + a.batch], ema)
                    for kk, vv in p_.items():
                        eparts[kk] = eparts.get(kk, 0.0) + vv
                eparts = {k: v / max(1, min(len(vp), 8 * a.batch) // a.batch) for k, v in eparts.items()}
            net.train()
            rec = {"step": step, "lr": sched.get_last_lr()[0], "train": parts, "val": vparts, "val_ema": eparts,
                   "elapsed_s": round(time.time() - t0, 1)}
            log["train"].append(parts)
            log["val"].append(rec)
            print(json.dumps(rec), flush=True)
    stats = {"x_mean": x_mean.cpu().numpy(), "x_std": x_std.cpu().numpy(), "y_mean": y_mean.cpu().numpy(), "y_std": y_std.cpu().numpy()}
    ck = {"net": net.state_dict(), "ema": ema.state_dict(), "stats": {k: v for k, v in stats.items()}, "args": vars(a),
          "steps": a.steps, "val_clips": sorted(int(c) for c in val_clips)}
    torch.save(ck, out_dir / "locogen_last.pt")
    ema.eval()
    export_meta = {"dataset": a.dataset, "steps": a.steps, "hidden": a.hidden, "modes": list(LG.MODES), "in_dim": LG.IN_DIM,
                   "out_dim": LG.OUT_DIM, "input_names": LG.input_names(), "output_names": LG.output_names(),
                   "cadence_table": meta["cadence_table"], "weights": "ema", "val": log["val"][-1]["val_ema"]}
    LG.export_onnx(ema, stats, str(out_dir / "locogen.onnx"), export_meta)
    log["final_val"] = log["val"][-1]
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    # ONNX vs torch check
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_dir / "locogen.onnx"), providers=["CPUExecutionProvider"])
    xs = torch.tensor(X[:512], device=dev)
    with torch.no_grad():
        ref = LG.NormalizedLocoGen(ema, *(torch.tensor(stats[k], device=dev) for k in ("x_mean", "x_std", "y_mean", "y_std")))(xs).cpu().numpy()
    got = sess.run(None, {"x": X[:512].astype(np.float32)})[0]
    log["onnx_vs_torch_max_abs"] = float(np.abs(ref - got).max())
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    print("DONE", json.dumps({"final_val": log["final_val"]["val_ema"], "onnx_vs_torch_max_abs": log["onnx_vs_torch_max_abs"]}), flush=True)


if __name__ == "__main__":
    main()
