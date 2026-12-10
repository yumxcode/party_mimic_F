#!/usr/bin/env python3
"""3-5 Hz band RMS and PSD peak of the pitch rate (wy) of a sim2sim rollout — with a validity guard.

The reported real-robot double-support "4 Hz pitch micro-oscillation" is a narrow-band phenomenon.
A phase mask must NOT be concatenated and then FFT-filtered: the double-support frames of a dance
clip are 10-12 short runs (1-10 frames, longest 0.2 s), shorter than one 3-5 Hz period (0.2-0.33 s);
concatenating them injects broadband energy at the seams and the resulting "band RMS" is dominated by
the run lengths and offsets, not by the 4 Hz component.

This tool therefore reports:
  * a contiguous band-pass: filter the whole continuous wy (FFT, Hann window, 3-5 Hz), then take the
    RMS over the phase mask (``band_rms_*_contig``) — the defensible number;
  * the naive concatenated band RMS (``band_rms_*``) only as a diagnostic, marked invalid when the
    longest contiguous run is shorter than one period at the band's lowest frequency;
  * the phase-run census (number of runs, longest run in frames/seconds) and the number of FFT bins
    inside the band, so the reader can see whether a phase is resolvable at all.

Usage:
  python tools/f1_wy_band.py --rollout eval/f1_sim2real/wy_old.npz eval/f1_sim2real/wy_dr0.5.npz \
      --names old dr0.5 --out eval/f1_sim2real/wy_band.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def runs(mask: np.ndarray) -> tuple[int, int]:
    """(number of contiguous True runs, longest run in frames)."""
    m = np.asarray(mask, int)
    d = np.diff(np.concatenate(([0], m, [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    lens = ends - starts
    return int(len(lens)), int(lens.max()) if len(lens) else 0


def _fft(x: np.ndarray, dt: float):
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    if n < 8:
        return None
    X = np.fft.rfft(x * np.hanning(n))
    fr = np.fft.rfftfreq(n, dt)
    return X, fr, n


def band_rms_contig(x: np.ndarray, mask: np.ndarray, dt: float, lo: float, hi: float) -> float | None:
    """Band-pass the whole continuous signal, then RMS over the mask (no seam artifacts)."""
    out = _fft(x, dt)
    if out is None:
        return None
    X, fr, n = out
    X[(fr < lo) | (fr > hi)] = 0
    y = np.fft.irfft(X, n)
    if not np.any(mask):
        return None
    return float(np.sqrt((y[mask] ** 2).mean()))


def band_rms_concat(x: np.ndarray, mask: np.ndarray, dt: float, lo: float, hi: float) -> float | None:
    """Diagnostic only: concatenate the masked frames and band-pass them (invalid for short runs)."""
    if not np.any(mask):
        return None
    out = _fft(x[mask], dt)
    if out is None:
        return None
    X, fr, n = out
    X[(fr < lo) | (fr > hi)] = 0
    y = np.fft.irfft(X, n)
    return float(np.sqrt((y ** 2).mean()))


def psd_peak_concat(x: np.ndarray, mask: np.ndarray, dt: float, lo: float = 2.0, hi: float = 8.0):
    """Diagnostic only: PSD peak of the concatenated masked frames (bin-quantized for short runs)."""
    if not np.any(mask):
        return None
    out = _fft(x[mask], dt)
    if out is None:
        return None
    X, fr, n = out
    m = (fr >= lo) & (fr <= hi)
    if not m.any():
        return None
    i = int(np.argmax(np.abs(X[m])))
    return [float(fr[m][i]), float(np.abs(X[m][i]))]


def band_bins(n: int, dt: float, lo: float, hi: float) -> int:
    fr = np.fft.rfftfreq(n, dt)
    return int(((fr >= lo) & (fr <= hi)).sum())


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
    lo, hi = args.band
    min_frames = int(math.ceil((1.0 / lo) / args.dt))  # one period at the band's lowest frequency
    out = {"band_hz": args.band, "dt": args.dt, "min_frames_for_one_period": min_frames, "files": []}
    for name, p in zip(names, args.rollout):
        d = np.load(p)
        wy, ph = d["wy"], d["phase"]
        double = ph == 1
        flight = ph == 0
        single = ph == 2
        n_double, long_double = runs(double)
        n_flight, long_flight = runs(flight)
        n_single, long_single = runs(single)
        valid = long_double >= min_frames
        rec = {
            "name": name, "file": p, "frames": int(len(wy)),
            "wy_std_all": round(float(wy.std()), 5),
            "wy_std_double": round(float(wy[double].std()), 5) if double.any() else None,
            # defensible: continuous band-pass, then phase-mask RMS
            "band_rms_all_contig": None if band_rms_contig(wy, np.ones(len(wy), bool), args.dt, lo, hi) is None
            else round(band_rms_contig(wy, np.ones(len(wy), bool), args.dt, lo, hi), 5),
            "band_rms_double_contig": None if band_rms_contig(wy, double, args.dt, lo, hi) is None
            else round(band_rms_contig(wy, double, args.dt, lo, hi), 5),
            # diagnostic: concatenated phase frames (invalid when runs are shorter than one period)
            "band_rms_double_concat": None if band_rms_concat(wy, double, args.dt, lo, hi) is None
            else round(band_rms_concat(wy, double, args.dt, lo, hi), 5),
            "psd_peak_double_concat": psd_peak_concat(wy, double, args.dt),
            "double_valid": bool(valid),
            "double_invalid_reason": None if valid else (
                f"longest double-support run {long_double} frames = {long_double * args.dt:.2f} s < "
                f"one period at {lo} Hz ({min_frames} frames = {min_frames * args.dt:.2f} s)"),
            "double_runs": n_double, "double_longest_frames": long_double,
            "double_longest_s": round(long_double * args.dt, 3),
            "double_bins_in_band": band_bins(int(double.sum()), args.dt, lo, hi),
            "flight_runs": n_flight, "flight_longest_frames": long_flight,
            "flight_longest_s": round(long_flight * args.dt, 3),
            "single_runs": n_single, "single_longest_frames": long_single,
            "single_longest_s": round(long_single * args.dt, 3),
        }
        out["files"].append(rec)
        print(json.dumps(rec))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
