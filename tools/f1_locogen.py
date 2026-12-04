#!/usr/bin/env python3
"""LocoGen: the lightweight conditional locomotion generator (phase / mode conditioned network, PFNN-MANN family).

Per 50 Hz frame it maps
    phase (Fourier features sin/cos 2*pi*k*phi, k = 1..4), cadence (steps/s), command (vx, vy, wz) and a
    gait-mode one-hot (walk / run / stand)
to
    29 joint angles, root height, pelvis roll / pitch (relative to its yaw frame), the root velocity in the yaw
frame (auxiliary) and the two foot-contact probabilities.
The yaw itself and the root xy are integrated from the command by the stream builder (tools/f1_cmd_stream.py):
the root path is imposed, only the body is generated (FloodDiffusion-2 "clean path channels" idea).

The torch module is trained by scripts/f1_locogen_train.py (CPU or CUDA), exported to ONNX with the input /
output normalisation folded in, and run on CPU with onnxruntime (``LocoGenRuntime``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

N_J = 29
N_PHASE = 4
MODES = ("walk", "run", "stand")
IN_DIM = 2 * N_PHASE + 1 + 3 + len(MODES)  # 15
OUT_DIM = N_J + 1 + 2 + 3 + 2  # 37
PHASE_FREQS = np.arange(1, N_PHASE + 1, dtype=np.float64)


def phase_features(phase):
    phase = np.asarray(phase, np.float64).reshape(-1)
    return np.stack([f(2 * np.pi * k * phase) for k in PHASE_FREQS for f in (np.sin, np.cos)], -1).astype(np.float32)


def mode_onehot(mode):
    """mode: int / name -> one-hot (3,)"""
    if isinstance(mode, str):
        mode = MODES.index(mode)
    o = np.zeros(len(MODES), np.float32)
    o[int(mode)] = 1.0
    return o


def raw_input(phase, step_hz, cmd, mode, style=None) -> np.ndarray:
    """(IN_DIM,) [+ style dim] float32 raw generator input; ``style`` is the per-clip style embedding (v2 models)."""
    x = np.concatenate((phase_features(phase)[0], np.array([step_hz], np.float32), np.asarray(cmd, np.float32).reshape(3),
                        mode_onehot(mode))).astype(np.float32)
    return x if style is None else np.concatenate((x, np.asarray(style, np.float32))).astype(np.float32)


def input_names() -> list[str]:
    return [f"{'sin' if i % 2 == 0 else 'cos'}{PHASE_FREQS[i // 2]}phi" for i in range(2 * N_PHASE)] + ["step_hz", "vx", "vy", "wz", *MODES]


def output_names() -> list[str]:
    return [f"q{i}" for i in range(N_J)] + ["z", "roll", "pitch", "vx", "vy", "wz", "contact_l", "contact_r"]


class LocoGenRuntime:
    """ONNX inference (CPU): raw input (15,) -> dict of outputs."""

    def __init__(self, onnx_path: str, meta: dict | None = None):
        import json

        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.meta = meta or json.loads(Path(onnx_path).with_suffix(".json").read_text())
        self.cadence = self.meta["cadence_table"]["table"]
        self.styles = self.meta.get("style_table")  # v2: per-clip embeddings + mean speed + category
        self._style_cache = {}

    def style_for(self, mode: str, speed: float):
        """v2 models: the embedding of the training clip of this gait category whose mean speed is closest to the
        commanded speed (so the regressed gait keeps a real clip's stride / cadence); stand -> the mean embedding.
        v1 models: None."""
        if not self.styles:
            return None
        key = (mode, round(speed, 1))
        if key in self._style_cache:
            return self._style_cache[key]
        emb = np.asarray(self.styles["embedding"], np.float32)
        cat = np.asarray(self.styles["category"])
        vm = np.asarray(self.styles["v_mean"], np.float64)
        if mode == "stand":
            v = emb.mean(0)
        else:
            sel = np.nonzero(cat == ("run" if mode == "run" else "walk"))[0]
            v = emb[sel[np.argmin(np.abs(vm[sel] - speed))]]
        self._style_cache[key] = v
        return v

    def cadence_for(self, mode: str, speed: float) -> float:
        """median steps/s of the training data for the mode and speed (0.1 m/s bins, clamped)"""
        tab = self.cadence[mode]
        i = int(np.clip(round(speed / 0.1), 0, len(tab) - 1))
        # nearest non-empty bin
        for d in range(len(tab)):
            for j in (i - d, i + d):
                if 0 <= j < len(tab) and tab[j] > 0:
                    return float(tab[j])
        return 0.0

    def step(self, phase: float, step_hz: float, cmd, mode, style=None) -> dict:
        if style is None and self.styles:
            style = self.style_for(mode, float(np.hypot(cmd[0], cmd[1])))
        x = raw_input(phase, step_hz, cmd, mode, style)[None]
        y = self.sess.run(None, {"x": x})[0][0]
        return {"q": y[:N_J].copy(), "z": float(y[N_J]), "roll": float(y[N_J + 1]), "pitch": float(y[N_J + 2]),
                "v": y[N_J + 3:N_J + 6].copy(), "contact": 1.0 / (1.0 + np.exp(-y[N_J + 6:N_J + 8]))}  # logits -> probabilities


def build_torch_model(hidden=(512, 512, 512), in_dim=IN_DIM):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers, d = [], in_dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ELU()]
                d = h
            layers.append(nn.Linear(d, OUT_DIM))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    return Net()


class NormalizedLocoGen:
    """torch wrapper for export: raw input -> normalised MLP -> denormalised output (fold-in of the stats)."""

    def __init__(self, net, x_mean, x_std, y_mean, y_std):
        from torch import nn

        class _W(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net
                self.register_buffer("x_mean", x_mean)
                self.register_buffer("x_std", x_std)
                self.register_buffer("y_mean", y_mean)
                self.register_buffer("y_std", y_std)

            def forward(self, x):
                return self.y_mean + self.y_std * self.net((x - self.x_mean) / self.x_std)

        self.module = _W()

    def __call__(self, x):
        return self.module(x)

    def eval(self):
        self.module.eval()
        return self


def export_onnx(net, stats: dict, out: str, meta: dict):
    import torch

    dev = next(net.parameters()).device
    wrapped = NormalizedLocoGen(net, *(torch.tensor(stats[k], dtype=torch.float32, device=dev) for k in ("x_mean", "x_std", "y_mean", "y_std"))).eval()
    x = torch.zeros(1, meta["in_dim"], device=dev)
    torch.onnx.export(wrapped.module, (x,), out, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False,
                      dynamic_axes={"x": {0: "b"}, "y": {0: "b"}})
    import json

    Path(out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return out
