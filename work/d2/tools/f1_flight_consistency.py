#!/usr/bin/env python3
"""E0 / E1 measure: dynamic consistency of the flight phases of a run library (reference motions).

For every clip (PartyMimic npz, 50 Hz) the flight runs are those of tools/f1_gait_metrics.py (both soles'
lowest corner - 0.002 > contact_h, runs >= flight_min frames). For each run of >= fit_min frames the
pelvis height z(t) (body_pos_w[:, 0, 2]) is fitted with a parabola z = c0 + c1 t + c2 t^2; a dynamically
consistent ballistic arc has 2*c2 = -g (-9.81 m/s^2). Also reports the pelvis peak-to-peak over the run
and the takeoff / landing vertical velocities implied by the fit.

Usage:
    python tools/f1_flight_consistency.py --dir data/motions/f1_run --out work/e0_run_v7.json [--table out.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import f1_gait_metrics as GM  # noqa: E402

G = 9.81


def flight_consistency(npz: Path, contact_h: float = 0.03, flight_min: int = 2, fit_min: int = 4) -> dict:
    m = GM.sole_corners(npz, contact_h)
    fps, T = m["fps"], m["T"]
    z = m["root"][:, 2]
    flight = (m["sole_min"]["left"] > contact_h) & (m["sole_min"]["right"] > contact_h)
    runs = GM.runs_of(flight, flight_min)
    arcs = []
    for a, b in runs:
        n = b - a
        rec = {"start": int(a), "frames": int(n), "dur_s": float(n / fps), "z_ptp_cm": float((z[a:b].max() - z[a:b].min()) * 100),
               "clear_L_m": float(np.nanmin(m["sole_min"]["left"][a:b])), "clear_R_m": float(np.nanmin(m["sole_min"]["right"][a:b]))}
        if n >= fit_min:
            t = (np.arange(a, b) - a) / fps
            c = np.polyfit(t, z[a:b], 2)
            rec["a_z"] = float(2 * c[0])
            rec["v_z0"] = float(c[1])
            rec["fit_rms_cm"] = float(np.sqrt(np.mean((np.polyval(c, t) - z[a:b]) ** 2)) * 100)
            # ballistic height the pelvis would gain over this duration from rest at takeoff/landing symmetry
            rec["ballistic_ptp_cm"] = float(G * (n / fps) ** 2 / 8 * 100)
        arcs.append(rec)
    fitted = [r for r in arcs if "a_z" in r]
    return {
        "clip": npz.stem, "frames": int(T), "duration_s": float(T / fps),
        "flight_runs": len(runs), "flight_frames": int(sum(b - a for a, b in runs)),
        "flight_pct": float(sum(b - a for a, b in runs) / T * 100),
        "flight_dur_hist": {str(k): int(sum(1 for r in arcs if r["frames"] == k)) for k in sorted({r["frames"] for r in arcs})},
        "fitted_runs": len(fitted),
        "a_z_median": float(np.median([r["a_z"] for r in fitted])) if fitted else None,
        "a_z_min": float(min(r["a_z"] for r in fitted)) if fitted else None,
        "a_z_max": float(max(r["a_z"] for r in fitted)) if fitted else None,
        "n_consistent(|a_z+g|<=2)": int(sum(1 for r in fitted if abs(r["a_z"] + G) <= 2.0)),
        "z_ptp_median_cm": float(np.median([r["z_ptp_cm"] for r in fitted])) if fitted else None,
        "pelvis_z_ptp_clip_cm": float((z.max() - z.min()) * 100),
        "arcs": arcs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=None)
    ap.add_argument("--contact_h", type=float, default=0.03)
    args = ap.parse_args()
    rows = []
    for f in sorted(args.dir.glob("*.npz")):
        try:
            rows.append(flight_consistency(f, args.contact_h))
        except Exception as e:  # noqa: BLE001
            print(f"skip {f.name}: {e}", file=sys.stderr)
    tot_frames = sum(r["frames"] for r in rows)
    tot_flight = sum(r["flight_frames"] for r in rows)
    fitted = [arc for r in rows for arc in r["arcs"] if "a_z" in arc]
    summary = {
        "dir": str(args.dir), "clips": len(rows), "duration_s": tot_frames / 50.0,
        "flight_s": tot_flight / 50.0, "flight_pct": tot_flight / max(tot_frames, 1) * 100,
        "flight_runs": sum(r["flight_runs"] for r in rows), "fitted_runs": len(fitted),
        "a_z_median": float(np.median([a["a_z"] for a in fitted])) if fitted else None,
        "a_z_p10": float(np.percentile([a["a_z"] for a in fitted], 10)) if fitted else None,
        "a_z_p90": float(np.percentile([a["a_z"] for a in fitted], 90)) if fitted else None,
        "n_consistent": int(sum(1 for a in fitted if abs(a["a_z"] + G) <= 2.0)),
        "z_ptp_median_cm": float(np.median([a["z_ptp_cm"] for a in fitted])) if fitted else None,
        "ballistic_ptp_median_cm": float(np.median([a["ballistic_ptp_cm"] for a in fitted])) if fitted else None,
        "flight_dur_hist": {},
    }
    for r in rows:
        for k, v in r["flight_dur_hist"].items():
            summary["flight_dur_hist"][k] = summary["flight_dur_hist"].get(k, 0) + v
    args.out.write_text(json.dumps({"summary": summary, "clips": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    if args.table:
        out = ["| 片段 | 时长 s | 飞行段数 / 帧 | 飞行 % | 拟合段数 | a_z 中位 m/s²（min…max） | 自洽段数 | 骨盆 z 峰峰值 中位 cm | 弹道应有 cm |", "|---|---:|---|---:|---:|---|---:|---:|---:|"]
        for r in rows:
            az = f"{r['a_z_median']:.1f}（{r['a_z_min']:.1f}…{r['a_z_max']:.1f}）" if r["fitted_runs"] else "—"
            out.append(f"| `{r['clip']}` | {r['duration_s']:.1f} | {r['flight_runs']} / {r['flight_frames']} | {r['flight_pct']:.1f} | {r['fitted_runs']} | {az} | {r['n_consistent(|a_z+g|<=2)']} | {r['z_ptp_median_cm'] if r['z_ptp_median_cm'] is not None else float('nan'):.1f} | {np.median([a['ballistic_ptp_cm'] for a in r['arcs'] if 'ballistic_ptp_cm' in a]) if r['fitted_runs'] else float('nan'):.1f} |")
        s = summary
        out.append(f"| **库合计 {s['clips']} 段** | {s['duration_s']:.0f} | {s['flight_runs']} / {s['flight_s']*50:.0f}（{s['flight_s']:.1f} s） | {s['flight_pct']:.1f} | {s['fitted_runs']} | {s['a_z_median']:.1f}（p10 {s['a_z_p10']:.1f}…p90 {s['a_z_p90']:.1f}） | {s['n_consistent']} | {s['z_ptp_median_cm']:.1f} | {s['ballistic_ptp_median_cm']:.1f} |")
        out.append(f"\n飞行段长度分布（帧 @50 Hz）：{', '.join(f'{k} 帧 × {v}' for k, v in sorted(summary['flight_dur_hist'].items(), key=lambda kv: int(kv[0])))}")
        args.table.write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
