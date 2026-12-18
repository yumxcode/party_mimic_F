#!/usr/bin/env python3
"""Build an isolated F1 tracking dataset and its audit bundle (no downloads).

python tools/f1_unified_data.py --umr-root /path/to/UMR --out /new/private/output \
    --include-private-charleston

--umr-root accepts the checkout or its umr_data directory (F1 and F1_high).
A checkout with the pin locally available is checked against its tracked blobs;
an exported bundle is explicitly unverified. --inventory-only does not run FK
or copy references. --groups-json maps upstream relative NPZ paths (e.g.
F1_high/slowly_walk_v0/npz/x.npz) to reviewed source-group strings. Use the same
ID across related files. It adds links, never overrides inferred reservations.
--reserve-group can repeat; values are exact group aliases shown in the inventory.
Charleston is opt-in: private, noncommercial only. Only ref6 enters training;
m16 is the separate post-training target. Neither is a generalization result.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import pickletools
import re
import shutil
import subprocess
import sys
from zipfile import BadZipFile


REPO = Path(__file__).resolve().parents[1]
LATEST = "96221e13b3c792d0f717992dd221d4821ff56639"
OLD = "e4ea1c0767aea6e5724961ca751a4cf21334fe6f"
HIGH = {"walk_pure_v0.1": "walk", "slowly_walk_v0": "walk", "run_plus_v0.2": "run"}
HIGH_PRIORITY = {"slowly_walk_v0": 0, "run_plus_v0.2": 1, "walk_pure_v0.1": 2}
ROLL10 = ("--widen_deg", "9", "--smooth", "11", "--plant_flight", "bridge_final",
          "--pitch_thr_deg", "10", "--roll_thr_deg", "8", "--factor", "0.3", "--flatten_pad", "0")
DIAMOND = {"coefficient": 0.68, "reference_rad": [-0.52, 0.56],
           "acceptance_tolerance_rad": 1e-4, "d2_model_rad": [-0.55, 0.59]}
REFS = {
    "walk": ("f1_walk_holdout_roll_v6", ("LAFAN_slow_walk1_s2_weichai_f1_29", "Male2_B9_turn_left_90_weichai_f1_29")),
    "run": ("f1_run_holdout_roll", ("CMU_run_accM_C4_weichai_f1_29", "C7_run_backwards_weichai_f1_29")),
    "dance": ("f1_holdout", ("dance2_subject3_300_450",)),
}
OFFICIAL_GROUPS = {"lafan1:subject2", "lafan1:subject3", "accad:male2", "cmu:legacy-accm-c4", "take:c7runbackwards"}
TARGETS = {
    "ref6": ("work/d2/ref6/charleston.npz", "55e01e0b133c2931d2bd55b211b80d85145d826b6dda83ea6ec64d7868b94ca7"),
    "m16": ("work/d2/final/charleston.npz", "91cd352ca8ff65d327e5e0bcad53ab54ffc3f835e26ba18f390adb53c879d7fa"),
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def git_index(root):
    """Read both pinned trees without a fetch or consulting current HEAD."""
    repo = root.parent
    if root.name != "umr_data" or not (repo / ".git").exists():
        return None, None, "no checkout object database; pin not independently verified"

    def index(commit):
        p = subprocess.run(["git", "-C", str(repo), "ls-tree", "-rz", commit, "--",
                            "umr_data/F1", "umr_data/F1_high"], capture_output=True, check=True)
        result = {}
        for record in p.stdout.decode().split("\0"):
            if record:
                info, rel = record.split("\t", 1)
                if info.split()[1] == "blob" and rel.endswith(".npz"):
                    result[rel.split("/", 1)[1]] = info.split()[2]
        return result

    try:
        latest = index(LATEST)
    except subprocess.CalledProcessError:
        return None, None, "latest git tree unavailable locally; pin not independently verified"
    try:
        old = index(OLD)
    except subprocess.CalledProcessError:
        return latest, None, "old git tree unavailable; F1_high old/new status unknown"
    return latest, old, None


def blob_id(path):
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def source_aliases(*labels):
    """Conservative subject/session aliases, not a claim of exact trial identity."""
    aliases = set()
    for label in labels:
        if not label:
            continue
        s = str(label).lower().replace("\\", "/")
        for m in re.finditer(r"(?:subject|subj)[ _-]*0*(\d+)", s):
            if re.search(r"lafan|(?:walk|run|sprint|dance|fall|obstacle)\d+[_-]subject", s):
                aliases.add(f"lafan1:subject{int(m[1])}")
        for m in re.finditer(r"lafan[^/]*?[_-]s(\d+)(?!\d)", s):
            aliases.add(f"lafan1:subject{int(m[1])}")
        for m in re.finditer(r"(female|(?<!fe)male)[ _-]*0*(\d+)", s):
            aliases.add(f"accad:{m[1]}{int(m[2])}")
        for m in re.finditer(r"(?<![a-z0-9])([mf])([12])(?=[_-][bc]\d)", s):
            aliases.add(f"accad:{'male' if m[1] == 'm' else 'female'}{m[2]}")
        for m in re.finditer(r"cmu(?:[_/ -]+(?:run|walk|slow|locomotion))?[_/ -]+(\d{1,3})[_/ -](\d{2})(?!\d)", s):
            aliases.add(f"cmu:subject{int(m[1])}")
        if re.search(r"(?:cmu[_/ -]*)?(?:run[_/ -]*)?accm[_/ -]*c4\b", s.replace("_weichai", " ")):
            aliases.add("cmu:legacy-accm-c4")
        for m in re.finditer(r"hdm[_-]([a-z]{2})[_-]\d", s):
            aliases.add("hdm05:" + m[1])
        reha = re.search(r"rehazenter[_/ -]+(20\d{5})(?!\d)", s)
        if reha:
            aliases.add(f"rehazenter:subject{reha[1]}")
        if re.search(r"(?:^|/)(?:accad_running__)?c\d+[_-][a-z]", s) and not any(a.startswith("accad:") for a in aliases):
            # Unprefixed C-series release files may alias held-out ACCAD trials.
            aliases.add("accad:unattributed-c-series")
        if re.search(r"c7[^a-z0-9]+run[^a-z0-9]+backwards", s):
            aliases.add("take:c7runbackwards")
    return aliases


def metadata(path):
    import numpy as np

    result, missing = {}, []
    with np.load(path, allow_pickle=False) as d:
        for k in ("source_format", "source_data", "source_sequence_key", "source", "source_start", "source_end", "ground_z", "smpl_scale"):
            try:
                a = d[k]
                if a.size != 1:
                    raise ValueError("not scalar")
                x = a.item()
                if isinstance(x, bytes):
                    x = x.decode(errors="replace")
                if not isinstance(x, (str, int, float, bool)) or (isinstance(x, float) and not np.isfinite(x)) or str(x).strip().lower() in {"", "none", "nan", "unknown"}:
                    raise ValueError("empty or nonfinite")
                result[k] = x
            except (KeyError, ValueError, TypeError):
                missing.append(k)
    return result, missing


def index_metadata(root):
    """Keep exact upstream pack rows without treating published metrics as local gates."""
    rows, errors = {}, []
    for path in sorted((root / "F1_high").glob("*/index.csv")):
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    npz = row.get("npz") or ""
                    if npz.startswith("npz/") and ".." not in Path(npz).parts:
                        key = (path.parent / npz).relative_to(root).as_posix()
                        rows[key] = row
        except (OSError, UnicodeError, csv.Error) as exc:
            errors.append(dict(path=path.relative_to(root).as_posix(), error=str(exc)))
    return rows, errors


def inventory(root, reviewed):
    latest, old, issue = git_index(root)
    pack_rows, csv_errors = index_metadata(root)
    rows, evidence = [], []
    for family in ("F1", "F1_high"):
        for p in sorted((root / family).rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if p.suffix.lower() in {".json", ".csv", ".md"}:
                evidence.append({"path": rel, "sha256": sha256(p)})
            if p.suffix.lower() != ".npz":
                continue
            group = Path(rel).parts[1]
            source_error = None
            try:
                meta, missing = metadata(p)
            except (OSError, ValueError, EOFError, BadZipFile) as exc:
                meta, missing, source_error = {}, [], str(exc)
            # Use names plus embedded lineage; release folder names alone aren't trial IDs.
            pack_row = pack_rows.get(rel)
            aliases = source_aliases(p.stem, *(meta.get(k) for k in ("source_data", "source_sequence_key", "source")))
            if group == "slowly_walk_v0" and not aliases:
                aliases.add("slow-pack:unresolved")  # grouped for audit; not training evidence
            if rel in reviewed:
                aliases.add("reviewed:" + reviewed[rel])
            expected = latest.get(rel) if latest is not None else None
            verification = "unverified_export" if latest is None else (
                "verified" if expected and blob_id(p) == expected else "not_at_pin")
            if old is not None and expected:
                delta = "unchanged" if old.get(rel) == expected else ("changed" if rel in old else "added")
            else:
                delta = "unchanged" if family == "F1" and verification != "not_at_pin" else (
                    "added" if family == "F1_high" and group in {"slowly_walk_v0", "run_plus_v0.2"} and verification != "not_at_pin" else None)
            rows.append(dict(path=rel, id=hashlib.sha256(rel.encode()).hexdigest()[:20], sha256=sha256(p),
                             family=family, upstream_group=group, source_metadata=meta, metadata_unavailable=missing,
                             metadata_error=source_error, pack_index_row=pack_row,
                             pack_index_status=("available" if pack_row else "row_unavailable") if family == "F1_high" else "not_applicable",
                             aliases=sorted(aliases), pin_status=verification,
                             expected_git_blob=expected, release_delta=delta))
    missing = sorted(set(latest or ()) - {r["path"] for r in rows})
    return rows, dict(pin_diagnostic=issue, missing_pinned_files=missing, lineage_documents=evidence,
                      pack_index_errors=csv_errors,
                      missing_families=[f for f in ("F1", "F1_high") if not any(r["family"] == f for r in rows)],
                      unused_reviewed_paths=sorted(set(reviewed) - {r["path"] for r in rows}))


def assign_groups(rows, reserved):
    """Connected components by conservative aliases and identical file bytes."""
    index, parent = {}, list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for alias in [*row["aliases"], "sha256:" + row["sha256"]]:
            j = index.setdefault(alias, i)
            parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    for members in groups.values():
        aliases = set().union(*(set(row["aliases"]) for row in members))
        reasons = sorted(aliases & reserved)
        group_id = hashlib.sha256("\n".join(sorted(aliases) or sorted({r["sha256"] for r in members})).encode()).hexdigest()[:20]
        for r in members:
            r.update(source_group=group_id, reserved_by=reasons)
            r["split"] = "reserved" if reasons else ("candidate" if (aliases - {"slow-pack:unresolved"}) else "quarantine")
            if r["pin_status"] == "not_at_pin":
                r["split"] = "quarantine"


def category(row):
    rel = row["path"].split("/", 1)[1]
    group = row["upstream_group"]
    name = Path(rel).stem.lower()
    if any(x in name or x in group for x in ("recovery", "getting_up", "kick", "sway", "pivot", "martial", "charleston", "dance")):
        return "exclude"
    if row["family"] == "F1_high":
        return HIGH.get(group, "exclude")
    if group in {"s2_l", "stage2_in", "accad_running", "accad_male2_running", "accad_female1_running", "cmu_run"} or re.search(r"run|jog|sprint", name):
        return "run"
    if group in {"accad_walking", "accad_walking_extra", "cmu_locomotion", "hdm05_locomotion", "100style_locomotion",
                 "cmu_walk", "from_g1_walk", "cmu_slow_top25"} or re.search(r"walk|side|arc|diagonal|pause_restart", name):
        return "walk"
    return "exclude"


def _legacy_robot_joint_names(member):
    """Recognize only the historical NPY 1.0 / NumPy protocol-3 object vector.

    The reconstruction opcodes are matched as data, never interpreted. Only
    the BINUNICODE arguments in the 29 list slots are returned to the caller.
    """
    limit = 4096  # The complete historical member is well below this size.
    data = member.read(limit + 1)
    error = "unsupported legacy robot_joint_names encoding"
    if len(data) > limit or data[:8] != b"\x93NUMPY\x01\x00" or len(data) < 10:
        raise ValueError(error)
    end = 10 + int.from_bytes(data[8:10], "little")
    if end >= len(data) or data[end - 1:end] != b"\n":
        raise ValueError(error)
    try:
        header = ast.literal_eval(data[10:end].decode("ascii"))
    except (ValueError, TypeError, SyntaxError, RecursionError) as exc:
        raise ValueError(error) from exc
    if (not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}
            or header["descr"] != "|O" or header["fortran_order"] is not False
            or not isinstance(header["shape"], tuple) or header["shape"] != (29,)
            or type(header["shape"][0]) is not int):
        raise ValueError(error)

    ops = pickletools.genops(data[end:])
    memo_index = 0

    def take(code):
        op, arg, pos = next(ops)
        if op.name != code:
            raise ValueError(error)
        return arg, pos

    def expect(code, arg=None):
        if take(code)[0] != arg:
            raise ValueError(error)

    def memo():
        nonlocal memo_index
        expect("BINPUT", memo_index)
        memo_index += 1

    try:
        # _reconstruct(ndarray, (0,), b'b'), followed by the ndarray state.
        expect("PROTO", 3)
        for code, arg in (("GLOBAL", "numpy.core.multiarray _reconstruct"),
                          ("GLOBAL", "numpy ndarray")):
            expect(code, arg)
            memo()
        expect("BININT1", 0)
        expect("TUPLE1")
        memo()
        expect("SHORT_BINBYTES", b"b")
        memo()
        expect("TUPLE3")
        memo()
        expect("REDUCE")
        memo()
        expect("MARK")
        expect("BININT1", 1)
        expect("BININT1", 29)
        expect("TUPLE1")
        memo()

        # dtype('O8', False, True) and its exact object dtype state.
        expect("GLOBAL", "numpy dtype")
        memo()
        expect("BINUNICODE", "O8")
        memo()
        expect("NEWFALSE")
        expect("NEWTRUE")
        expect("TUPLE3")
        memo()
        expect("REDUCE")
        memo()
        expect("MARK")
        expect("BININT1", 3)
        expect("BINUNICODE", "|")
        memo()
        for code, arg in (("NONE", None), ("NONE", None), ("NONE", None),
                          ("BININT", -1), ("BININT", -1), ("BININT1", 63), ("TUPLE", None)):
            expect(code, arg)
        memo()
        expect("BUILD")
        expect("NEWFALSE")

        expect("EMPTY_LIST")
        memo()
        expect("MARK")
        names = []
        for _ in range(29):
            names.append(take("BINUNICODE")[0])
            memo()
        expect("APPENDS")
        expect("TUPLE")
        memo()
        expect("BUILD")
        _, stop = take("STOP")
    except (ValueError, StopIteration, OverflowError) as exc:
        raise ValueError(error) from exc
    if end + stop + 1 != len(data):
        raise ValueError(error)
    return names


def _raw_robot_joint_names(archive):
    key = "robot_joint_names"
    try:
        names = archive[key]  # The archive was opened with allow_pickle=False.
    except ValueError:
        member = key + ".npy"
        members = archive.zip.namelist()
        if key in members or members.count(member) != 1:
            raise ValueError("ambiguous or missing robot_joint_names.npy") from None
        with archive.zip.open(member) as stream:
            return _legacy_robot_joint_names(stream)
    if getattr(names, "shape", None) != (29,) or names.dtype.kind not in "US":
        raise ValueError("invalid F1 robot_joint_names string vector")
    return names.astype(str).tolist()


def decode_motion(path):
    """Return native p, wxyz quaternion, q in named order, and fps. No pickle."""
    import numpy as np
    f1_names = json.loads((REPO / "assets/f1/f1_urdf_limits.json").read_text())

    with np.load(path, allow_pickle=False) as d:
        fps = float(d["fps"].item())
        if "qpos" in d.files:
            qpos = np.asarray(d["qpos"], dtype=float)
            if qpos.ndim != 2 or qpos.shape[1] != 36:
                raise ValueError("expected UMR qpos [T,36]")
            names = _raw_robot_joint_names(d)
            p, quat, j = qpos[:, :3], qpos[:, 3:7], qpos[:, 7:]
        elif "root_pos_w" in d.files and "root_quat_w" in d.files:
            # F1_high mjlab tracking format (base_link, wxyz).
            names = d["joint_names"].astype(str).tolist()
            j = np.asarray(d["joint_pos"], dtype=float)
            p = np.asarray(d["root_pos_w"], dtype=float)
            quat = np.asarray(d["root_quat_w"], dtype=float)
        else:
            # PartyMimic or named multi-body tracking format.
            names = d["joint_names"].astype(str).tolist()
            j = np.asarray(d["joint_pos"], dtype=float)
            p, quat = np.asarray(d["body_pos_w"], dtype=float), np.asarray(d["body_quat_w"], dtype=float)
            if p.ndim != 3 or quat.ndim != 3 or p.shape[:2] != quat.shape[:2]:
                raise ValueError("expected tracking body_pos_w/body_quat_w [T,B,3/4]")
            if "body_names" in d.files:
                bodies = d["body_names"].astype(str).tolist()
                if len(bodies) != p.shape[1] or bodies.count("base_link") != 1:
                    raise ValueError("tracking base_link missing, ambiguous, or misaligned")
                base = bodies.index("base_link")
            elif p.shape[1] == 1:
                base = 0  # legacy PartyMimic single pelvis format
            else:
                raise ValueError("body_names unavailable for multi-body tracking input")
            p, quat = p[:, base], quat[:, base]
    t = len(p)
    if (len(names) != 29 or set(names) != set(f1_names) or j.shape != (t, 29) or p.shape != (t, 3)
            or quat.shape != (t, 4) or t < 2 or not np.isfinite(fps) or fps <= 0):
        raise ValueError("invalid motion dimensions, F1 joint names, or FPS")
    if not all(np.isfinite(v).all() for v in (p, quat, j)) or np.any(np.linalg.norm(quat, axis=1) < 1e-8):
        raise ValueError("nonfinite motion or zero quaternion")
    return p, quat, j, names, fps


def write_motion(path, p, q, j, names, fps, source):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, fps=np.float32(fps), joint_pos=j.astype(np.float32), body_pos_w=p[:, None].astype(np.float32),
             body_quat_w=q[:, None].astype(np.float32), joint_names=names, source=source)


def diamond_margins(joints, names):
    import numpy as np

    couplings = []
    c = DIAMOND["coefficient"]
    for side in ("left", "right"):
        p, r = (joints[:, names.index(f"{side}_ankle_{axis}_joint")] for axis in ("pitch", "roll"))
        couplings.extend((p + c * r, p - c * r))
    d = np.column_stack(couplings)
    lo, hi = DIAMOND["reference_rad"]
    h_lo, h_hi = DIAMOND["d2_model_rad"]
    return d, np.minimum(d - lo, hi - d), np.minimum(d - h_lo, h_hi - d)


def frame_diagnostics(m, args):
    import numpy as np
    import check_motion_f1 as g

    names, j = g.F1_JOINT_NAMES, m["joints"]
    q = m["quat_xyzw"] / np.linalg.norm(m["quat_xyzw"], axis=1, keepdims=True)
    lim = np.minimum(j - m["jlo"], m["jup"] - j)
    v_lim = np.array([m["limits"][n][2] * (2 if "wrist" in n else args.vel_margin) for n in names])
    z = m["root_pos"][:, 2]
    soles = np.stack([m["sole_z"][s] for s in ("left", "right")], axis=1)
    pitch = np.degrees(np.arctan2(soles[..., [0, 2]].mean(-1) - soles[..., [1, 3]].mean(-1), g.FOOT_LEN))
    roll = np.degrees(np.arctan2(soles[..., [2, 3]].mean(-1) - soles[..., [0, 1]].mean(-1), g.FOOT_WID))
    hip = m["hip_pos"]["left"] - m["hip_pos"]["right"]
    ankles = m["ank_pos"]["left"] - m["ank_pos"]["right"]
    ratio = np.sum(hip * ankles, axis=1) / np.sum(hip * hip, axis=1)
    d, margin, physical = diamond_margins(j, names)
    return dict(frame=np.arange(len(j)), time_s=np.arange(len(j)) / m["fps"], joint_names=names,
                diamond_columns=["left_sum", "left_diff", "right_sum", "right_diff"],
                diamond_value_rad=d, diamond_reference_margin_rad=margin, diamond_d2_model_margin_rad=physical,
                joint_box_margin_rad=lim, joint_velocity_margin_rad_s=v_lim - np.abs(np.diff(j, axis=0)) * m["fps"],
                quaternion_dot_margin=(q[:-1] * q[1:]).sum(1) - 0.1,
                ground_margin_m=soles.min(axis=(1, 2)) - g.FOOT_SPHERE_R + args.penetration_tol,
                self_clearance_margin_m=m["self_min"] - args.self_clearance,
                root_height_margin_m=np.minimum(z - args.height_range[0], args.height_range[1] - z),
                contact_margin_m=args.contact_h - soles.min(-1), pitch_margin_deg=args.pitch_lim - abs(pitch),
                roll_margin_deg=args.roll_lim - abs(roll), arm_saturation_margin_rad=lim[:, g.ARM_JOINT_IDX] - args.arm_sat_margin,
                stance_gap_over_hip_width=ratio, hip_adduction_deg=np.degrees(j[:, [names.index("left_hip_roll_joint"),
                                                                                names.index("right_hip_roll_joint")]]) * [-1, 1],
                xy_speed_mps=np.linalg.norm(np.diff(m["root_pos"][:, :2], axis=0), axis=1) * m["fps"])


def report_window(metrics, frames, a, b, args, skill, pinned):
    import numpy as np
    import f1_build_walk_run_library as lib
    import f1_gate_windows as gates

    rep = gates.gate_window(metrics, a, b, args)
    if skill in {"walk", "run"}:
        rep["_joints"] = metrics["joints"][a:b]
        _, failed, waivers = lib.evaluate(rep, skill, pinned)
        del rep["_joints"]
    else:
        failed, waivers = [k for k, v in rep.items() if isinstance(v, dict) and not v["pass"]], []
    d = frames["diamond_reference_margin_rad"][a:b]
    hard = frames["diamond_d2_model_margin_rad"][a:b]
    nd = int((d < -DIAMOND["acceptance_tolerance_rad"]).any(axis=1).sum())
    nhard = int((hard < 0).any(axis=1).sum())
    rep["ankle_diamond"] = dict(pass_=nd == nhard == 0, bad_frames=nd, d2_model_bad_frames=nhard,
                                min_reference_margin_rad=float(d.min()), min_d2_model_margin_rad=float(hard.min()))
    rep["ankle_diamond"]["pass"] = rep["ankle_diamond"].pop("pass_")
    if nd or nhard:
        failed.append("ankle_diamond")
    v = frames["xy_speed_mps"][a:b - 1]
    vm, vp = float(v.mean()), float(np.percentile(v, 95))
    speed_ok = skill != "run" or (vm <= 2.4 and vp <= 2.7)
    rep["speed"] = dict(mean_mps=vm, p95_mps=vp, cap_applied=skill == "run", **{"pass": speed_ok})
    if not speed_ok:
        failed.append("run_speed")
    rep.update(interval=[a, b], legacy_nine_gate_pass=rep["pass"], failed=failed, waivers=waivers)
    rep["pass"] = not failed
    return rep


def select_windows(length, evaluate, window=200, stride=50, min_frames=125):
    """Whole clip first; otherwise retain audit of all tried windows."""
    reports = [evaluate(0, length)]
    if reports[0]["pass"]:
        return reports, [reports[0]]
    for a in range(0, length - min_frames + 1, stride):
        b = min(length, a + window)
        if (a, b) != (0, length):
            reports.append(evaluate(a, b))
    selected = []
    for rep in sorted(reports[1:], key=lambda r: (r["interval"][0] - r["interval"][1], r["interval"][0])):
        a, b = rep["interval"]
        if rep["pass"] and all(b <= r["interval"][0] or a >= r["interval"][1] for r in selected):
            selected.append(rep)
    return reports, sorted(selected, key=lambda r: r["interval"])


class Builder:
    def __init__(self, out, project_ankles=False):
        import mujoco
        import check_motion_f1 as g
        import f1_gate_windows as gates
        from f1_umr_to_pm_npz import Fk

        self.out = out
        self.project_ankles = project_ankles
        self.fk = Fk()
        self.limits = g.urdf_limits()
        # The legacy builder writes a temporary XML; keep it in the new output tree.
        legacy_tmp, legacy_xml = g.TMP_DIR, g.F1_XML
        try:
            g.TMP_DIR = out
            g.F1_XML = REPO / "work/d2/assets/f1/f1_party.xml"
            self.model = gates.build_model()
        finally:
            g.TMP_DIR, g.F1_XML = legacy_tmp, legacy_xml
        self.data = mujoco.MjData(self.model)

    @staticmethod
    def gate_args(skill):
        import f1_build_walk_run_library as lib

        a = lib.gate_args()
        if skill in {"walk", "run"}:
            a.gate7_mode, a.pitch_lim, a.roll_lim, a.stance_min_frames = "loaded", 15., 10., 8
        return a

    def measure(self, path, sidecar, args):
        import numpy as np
        from f1_build_walk_run_library import per_frame_metrics_npz

        metrics = per_frame_metrics_npz(path, self.model, self.data)
        frames = frame_diagnostics(metrics, args)
        np.savez_compressed(sidecar, **frames)
        return metrics, frames

    def prepare(self, root, row, allow_training):
        import numpy as np
        from f1_umr_to_pm_npz import resample

        src = root / row["path"]
        row["category"] = skill = category(row)
        row["status"] = row["split"] if row["split"] != "candidate" else ("excluded_category" if skill == "exclude" else "pending")
        base = self.out / "audit" / row["id"]
        base.mkdir(parents=True)
        p, q, j, names, fps = decode_motion(src)
        row.update(native_fps=fps, native_frames=len(p), native_interval=[0, len(p)])
        j = j[:, [names.index(n) for n in self.fk.mj_order]]
        qnorm = q / np.linalg.norm(q, axis=1, keepdims=True)
        args = self.gate_args(skill)
        pins = set()
        for k, n in enumerate(self.fk.mj_order):
            if "wrist" in n:
                lo, hi, _ = self.limits[n]
                if np.mean((j[:, k] <= lo + .05) | (j[:, k] >= hi - .05)) >= .9:
                    pins.add(n)
        row["source_pinned_wrists"] = sorted(pins)
        raw = base / "native.npz"
        write_motion(raw, p, q, j, self.fk.mj_order, fps, row["path"])
        raw_sidecar = base / "native.frames.npz"
        m, f = self.measure(raw, raw_sidecar, args)
        raw_report = report_window(m, f, 0, len(j), args, skill, pins)
        dump(base / "native.gates.json", raw_report)
        row["native_artifacts"] = self.artifacts(raw, raw_sidecar, base / "native.gates.json")
        if row["status"] != "pending":
            return []
        if not allow_training:
            row["status"] = "duplicate_bytes"
            return []
        if fps != 50:
            p, qnorm, j, _ = resample(p, qnorm, j, fps, 50.)
        if len(j) < 2:
            raise ValueError("fewer than two frames after 50 Hz conversion")
        # Same UMR base-link FK as the existing converter, without optional lift.
        bp, bq = np.empty_like(p), np.empty_like(qnorm)
        for t in range(len(j)):
            d = self.fk.forward(p[t], qnorm[t], j[t])
            bp[t], bq[t] = d.xpos[self.fk.bid0], d.xquat[self.fk.bid0]
        norm, recipe = base / "normalized50.npz", base / "roll10.npz"
        write_motion(norm, bp, bq, j, self.fk.mj_order, 50, row["path"])
        cmd = [sys.executable, str(REPO / "tools/f1_walkrun_recipe.py"), "--npz", str(norm), "--out", str(recipe), *ROLL10]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode:
            raise ValueError(f"roll10 returned {proc.returncode}: {proc.stderr[-2000:]}")
        if self.project_ankles:
            # Same coordinate projection as D2 Charleston: clamp both p±k*r
            # jointly in the preparation inset, then invert. Preserve the
            # pre-projection lowest sole height; rerun every gate and retain
            # the unprojected trajectory. No gate or accepted ID is waived.
            p_new, q_new, j_new, names_new, fps_new = decode_motion(recipe)
            before, _ = self.measure(recipe, base / "roll10.before.frames.npz", args)
            k = DIAMOND["coefficient"]
            for side in ("left", "right"):
                ip, ir = (names_new.index(f"{side}_ankle_{a}_joint") for a in ("pitch", "roll"))
                u = np.clip(j_new[:, ip] + k * j_new[:, ir], -.519, .559)
                v = np.clip(j_new[:, ip] - k * j_new[:, ir], -.519, .559)
                j_new[:, ip], j_new[:, ir] = (u + v) / 2, (u - v) / (2 * k)
            projected = base / "roll10.diamond.npz"
            write_motion(projected, p_new, q_new, j_new, names_new, fps_new, row["path"])
            after, _ = self.measure(projected, base / "roll10.projected.frames.npz", args)
            min_z = lambda m: np.minimum(m["sole_z"]["left"].min(-1), m["sole_z"]["right"].min(-1))
            p_new[:, 2] += min_z(before) - min_z(after)
            write_motion(projected, p_new, q_new, j_new, names_new, fps_new, row["path"])
        else:
            projected = recipe
        sidecar = base / "roll10.frames.npz"
        m, f = self.measure(projected, sidecar, args)
        length = len(m["joints"])
        if length != len(j):
            raise ValueError("roll10 changed frame count; interval lineage cannot be inherited")
        reports, selected = select_windows(length, lambda a, b: report_window(m, f, a, b, args, skill, pins))
        report = base / "roll10.gates.json"
        dump(report, {"thresholds": vars(args), "windows": reports, "selected": [s["interval"] for s in selected]})
        row["processed_artifacts"] = self.artifacts(norm, recipe, Path(str(recipe) + ".json"), sidecar, report)
        row["status"] = "accepted" if selected else "rejected_gates"
        if self.project_ankles:
            row["processed_artifacts"].extend(self.artifacts(projected, base / "roll10.before.frames.npz"))
        motion = decode_motion(projected)
        outputs = []
        for s in selected:
            a, b = s["interval"]
            path = self.out / "train" / skill / f"{row['id']}_{a}_{b}.npz"
            write_motion(path, motion[0][a:b], motion[1][a:b], motion[2][a:b], motion[3], 50, row["path"])
            outputs.append(dict(**self.artifact(path), category=skill, split="train", source=row["path"],
                                source_sha256=row["sha256"], source_group=row["source_group"],
                                source_motion_id=row["id"], interval_50hz=[a, b],
                                # Time of first and last emitted samples in source-local coordinates.
                                native_sample_bounds=[a * fps / 50, (b - 1) * fps / 50],
                                frames=b - a, fps=50, gates=s))
        return outputs

    def artifact(self, path):
        return dict(path=path.relative_to(self.out).as_posix(), sha256=sha256(path))

    def artifacts(self, *paths):
        return [self.artifact(path) for path in paths]

    def copy_reference(self, src, relative, skill, **lineage):
        # Target and official holdout bytes are never transformed or filtered by gates.
        dest = self.out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        p, q, j, names, fps = decode_motion(dest)
        base = self.out / "audit" / "references" / relative.stem
        base.mkdir(parents=True, exist_ok=True)
        args = self.gate_args(skill)
        pm = base / "gate_input.npz"
        write_motion(pm, p, q, j, names, fps, src.name)
        sidecar, report = base / "frames.npz", base / "gates.json"
        m, frames = self.measure(pm, sidecar, args)
        dump(report, report_window(m, frames, 0, len(j), args, skill, set()))
        return dict(**self.artifact(dest), source=str(src.relative_to(REPO) if src.is_relative_to(REPO) else src), source_sha256=sha256(src),
                    category=skill, frames=len(p), fps=fps, artifacts=self.artifacts(sidecar, report), **lineage)


def validate_output(root, out):
    if out.exists() or out.is_symlink():
        raise ValueError("output must be a new directory")
    protected = (root, REPO / "data", REPO / "work/d2", REPO / "tools", REPO / "tests", REPO / "assets", REPO / "docs")
    if any(out == p or out.is_relative_to(p) for p in protected):
        raise ValueError("output may not be inside input or a legacy directory")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--umr-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inventory-only", action="store_true")
    ap.add_argument("--project-ankles", action="store_true", help="D2 inset coupled projection, then recheck all gates")
    ap.add_argument("--groups-json", type=Path)
    ap.add_argument("--reserve-group", action="append", default=[])
    ap.add_argument("--include-private-charleston", action="store_true")
    ap.add_argument("--charleston-ref6", type=Path, help="alternate local path (same exact SHA-256 required)")
    ap.add_argument("--charleston-m16", type=Path, help="alternate local path (same exact SHA-256 required)")
    args = ap.parse_args(argv)
    root = args.umr_root.resolve()
    if (root / "umr_data").is_dir():
        root /= "umr_data"
    out = args.out.resolve()
    try:
        validate_output(root, out)
        if args.out.is_symlink():
            raise ValueError("output may not be a symlink")
        reviewed = json.loads(args.groups_json.read_text()) if args.groups_json else {}
        if not isinstance(reviewed, dict) or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in reviewed.values()):
            raise ValueError("groups JSON must map upstream paths to nonempty trimmed group strings")
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    rows, upstream = inventory(root, reviewed)
    assign_groups(rows, OFFICIAL_GROUPS | set(args.reserve_group))
    upstream["requested_root"] = str(root)
    upstream["override_sha256"] = sha256(args.groups_json) if args.groups_json else None
    if not rows:
        upstream["input_diagnostic"] = "no local F1/F1_high NPZ input; no training build attempted"
    out.mkdir(parents=True, exist_ok=False, mode=0o700 if args.include_private_charleston else 0o755)
    if args.inventory_only or not rows:
        for row in rows:
            row["category"] = category(row)
    dump(out / "inventory.json", dict(latest=LATEST, old=OLD, upstream=upstream, sources=rows))
    if args.inventory_only or not rows:
        print(f"{len(rows)} UMR motions inventoried in {out}")
        return 0 if rows else 2
    builder = Builder(out, project_ankles=args.project_ankles)
    trace_paths = ["tools/f1_unified_data.py", "tools/f1_umr_to_pm_npz.py", "tools/f1_walkrun_recipe.py",
                   "tools/check_motion_f1.py", "tools/f1_gate_windows.py", "tools/f1_build_walk_run_library.py",
                   "assets/f1/f1_party.xml", "assets/f1/f1_urdf_limits.json", "work/d2/final/f1_party.xml"]
    tools_sha256 = {p: sha256(REPO / p) if (REPO / p).is_file() else None for p in trace_paths}
    manifest = dict(schema_version=1, umr_latest=LATEST, umr_old=OLD, upstream=upstream, reference_diagnostics=[],
                    tools_sha256=tools_sha256,
                    roll10=list(ROLL10), diamond=DIAMOND, project_ankles=args.project_ankles,
                    official_reserved_aliases=sorted(OFFICIAL_GROUPS),
                    user_reserved_aliases=sorted(set(args.reserve_group)), train=[], holdout=[], targets=[],
                    gate_thresholds={k: vars(builder.gate_args(k)) for k in ("walk", "run", "dance")},
                    notes=["Kinematic gates are reference quality checks, not policy or hardware acceptance.",
                           "Frame margins are sampled at frame i; T-1 arrays describe transition i to i+1.",
                           "Missing actor/session provenance is not inferred from clip count; unknowns are quarantined.",
                           "Identical NPZ bytes are deduplicated; different retargets/crops may still overlap within train."])
    used = set()
    order = sorted(rows, key=lambda r: (HIGH_PRIORITY.get(r["upstream_group"], 3), r["path"]))
    for row in order:
        try:
            clips = builder.prepare(root, row, row["sha256"] not in used)
            manifest["train"].extend(clips)
            if clips:
                used.add(row["sha256"])
        except (ValueError, OSError, KeyError, EOFError, BadZipFile) as exc:
            row.update(status="processing_error", diagnostic=str(exc))
    for skill, (folder, stems) in REFS.items():
        for stem in stems:
            src = REPO / "data/testsets" / folder / (stem + ".npz")
            try:
                manifest["holdout"].append(builder.copy_reference(src, Path("holdout") / skill / src.name, skill,
                                                                    split="official_holdout", reserved_aliases=sorted(source_aliases(stem))))
            except (ValueError, OSError, KeyError, EOFError, BadZipFile) as exc:
                manifest["reference_diagnostics"].append(dict(role="official_holdout", input=str(src), error=str(exc)))
    if args.include_private_charleston:
        valid = {}
        for name, (relative, expected) in TARGETS.items():
            src = (getattr(args, "charleston_" + name) or (REPO / relative)).resolve()
            if src.is_file() and sha256(src) == expected:
                valid[name] = src
            else:
                manifest["reference_diagnostics"].append(dict(role=name, input=str(src), expected_sha256=expected,
                                                              error="exact Charleston file unavailable; no substitute"))
        if len(valid) == len(TARGETS):
            for name, src in valid.items():
                relative = Path("train/charleston/ref6.npz" if name == "ref6" else "targets/charleston/m16.npz")
                try:
                    ref = builder.copy_reference(src, relative, "charleston", role=name,
                        split="train_target" if name == "ref6" else "post_train_target", generalization=False,
                        source_group="charleston_private_prior", authorization="user-authorized private noncommercial prior")
                    manifest["targets"].append(ref)
                    if name == "ref6":
                        manifest["train"].append(ref)
                except (ValueError, OSError, KeyError, EOFError, BadZipFile) as exc:
                    manifest["reference_diagnostics"].append(dict(role=name, input=str(src), error=str(exc)))
    else:
        manifest["reference_diagnostics"].append(dict(role="Charleston", error="not requested; requires --include-private-charleston"))
    manifest["source_status_counts"] = dict(Counter(r["status"] for r in rows))
    manifest["train_frames_by_category"] = {k: sum(r["frames"] for r in manifest["train"] if r["category"] == k)
                                             for k in ("walk", "run", "charleston")}
    dump(out / "inventory.json", dict(latest=LATEST, old=OLD, upstream=upstream, sources=rows))
    dump(out / "manifest.json", manifest)
    train_loco = sum(r["category"] in {"walk", "run"} for r in manifest["train"])
    print(f"{len(rows)} sources, {train_loco} locomotion train clips; see {out / 'manifest.json'}")
    return 0 if train_loco and (not args.include_private_charleston or len(manifest["targets"]) == 2) else 2


if __name__ == "__main__":
    raise SystemExit(main())
