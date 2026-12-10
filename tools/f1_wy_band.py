#!/usr/bin/env python3
"""3-5 Hz band RMS and PSD peak of the pitch rate (wy) of a sim2sim rollout.

The reported real-robot double-support "4 Hz pitch micro-oscillation" is a narrow-band phenomenon:
total wy_std is dominated by the motion content, so a 4 % drop of the total does not show whether the
4 Hz component improved. This tool reports, per rollout (whole clip and double support):

  * wy_std, 3-5 Hz band RMS (FFT band-pass, Hann window), and the PSD peak frequency in 2-8 Hz.

Usage:
  python tools/f1_wy_band.py --rollout eval/f1_sim2real/wy_old.npz eval/f1_sim2real/wy_dr0.5.npz \
      --names old dr0.5 --out eval/f1_sim2real/wy_band.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def band_rms(x: np.ndarray, dt: float, lo: float, hi: float) -> float | None:
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    if n < 8:
        return None
    X = np.fft.rfft(x * np.hanning(n))
    fr = np.fft.rfftfreq(n, dt)
    X[(fr < lo) | (fr > hi)] = 0
    y = np.fft.irfft(X, n)
    return float(np.sqrt((y ** 2).mean()))


def psd_peak(x: np.ndarray, dt: float, lo: float = 2.0, hi: float = 8.0):
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    if n < 8:
        return None
    X = np.abs(np.fft.rfft(x * np.hanning(n)))
    fr = np.fft.rfftfreq(n, dt)
    m = (fr >= lo) & (fr <= hi)
    if not m.any():
        return None
    i = int(np.argmax(X[m]))
    return [float(fr[m][i]), float(X[m][i])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", nargs="+", required=True, help="rollout npz with wy and phase (tools/f1_sim2real_metrics.py)")
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band", nargs=2, type=float, default=[3.0, 5.0], help="band-pass Hz for the RMS (default 3-5)")
    ap.add_argument("--dt", type=float, default=0.02)
    args = ap.parse_args()
    names = args.names or [Path(p).stem for p in args.rollout]
    assert len(names) == len(args.rollout)
    out = {"band_hz": args.band, "dt": args.dt, "files": []}
    for name, p in zip(names, args.rollout):
        d = np.load(p)
        wy, ph = d["wy"], d["phase"]
        double = wy[ph == 1]
        rec = {
            "name": name, "file": p, "frames": int(len(wy)),
            "wy_std_all": round(float(wy.std()), 5),
            "wy_std_double": round(float(double.std()), 5) if len(double) else None,
            "band_rms_all": None if band_rms(wy, args.dt, *args.band) is None else round(band_rms(wy, args.dt, *args.band), 5),
            "band_rms_double": (round(band_rms(double, args.dt, *args.band), 5)
                                 if len(double) >= 8 and band_rms(double, args.dt, *args.band) is not None else None),
            "psd_peak_all": psd_peak(wy, args.dt),
            "psd_peak_double": psd_peak(double, args.dt) if len(double) >= 8 else None,
        }
        out["files"].append(rec)
        print(json.dumps(rec))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
