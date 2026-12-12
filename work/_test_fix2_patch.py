"""Local test of tools/patch_partymimic_fix2.py against the A22-patched PartyMimic copies pulled from ucloud
(work/pm_ucloud_src_a23/{mdp.py,train.py}). Modes:
  fresh      : apply everything as tools/patch_partymimic_fix2.py __main__ does, then again (idempotency)
  ucloud_now : reproduce the state on ucloud after the first scans (v1 reward terms applied; tilt patch applied with
               xi_layout inside RewardCfg), then run __main__ (must repair, add the v2 terms and finish cleanly)
Parses the results and checks that xi_layout is a keyword of the MDP(...) call (not of RewardCfg(...))."""
import ast
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
tmp = root / "work" / "_patchtest_fix2"
mode = sys.argv[1] if len(sys.argv) > 1 else "fresh"
if tmp.exists():
    shutil.rmtree(tmp)
(tmp / "src" / "partymimic").mkdir(parents=True)
for f in ("mdp.py", "train.py"):
    shutil.copy(root / "work" / "pm_ucloud_src_a23" / f, tmp / "src" / "partymimic" / f)
sys.path.insert(0, str(root / "tools"))
import patch_partymimic_fix2 as P  # noqa: E402

if mode == "ucloud_now":
    P.patch_reward_terms(tmp)
    t = tmp / "src" / "partymimic" / "train.py"
    t.write_text(t.read_text().replace(
        'w_foot_slip=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0"))))',
        'w_foot_slip=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0")), xi_layout=layout))'))
    m = tmp / "src" / "partymimic" / "mdp.py"
    src = m.read_text()
    src = src.replace(
        "from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_log, yaw_mat",
        "import os\n\nfrom .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_exp, so3_log, yaw_mat")
    src = src.replace("from .sensing import SensingCfg, obs_noise\n",
                      'from .sensing import SensingCfg, obs_noise\n\n_F1_TILT_IN_OBS = os.environ.get("PM_F1_TILT_IN_OBS", "0") == "1"\n')
    m.write_text(src)
    print("---- __main__ on the ucloud state (must repair train.py, add v2 terms, finish) ----")
    P.patch_reward_terms(tmp)
    P.patch_reward_terms_v2(tmp)
    P.patch_reward_terms_v3(tmp)
    P.patch_reward_terms_v4(tmp)
    P.patch_tilt_in_obs(tmp)
else:
    P.patch_reward_terms(tmp)
    P.patch_reward_terms_v2(tmp)
    P.patch_reward_terms_v3(tmp)
    P.patch_reward_terms_v4(tmp)
    P.patch_tilt_in_obs(tmp)
print("---- second run (must be a no-op) ----")
P.patch_reward_terms(tmp)
P.patch_reward_terms_v2(tmp)
P.patch_reward_terms_v3(tmp)
P.patch_reward_terms_v4(tmp)
P.patch_tilt_in_obs(tmp)


def check(name):
    src = (tmp / "src" / "partymimic" / name).read_text()
    tree = ast.parse(src)
    print(name, "syntax ok,", len(src.splitlines()), "lines")
    return src, tree


mdp_src, _ = check("mdp.py")
train_src, tree = check("train.py")
ok = False
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "MDP":
        kw = [k.arg for k in node.keywords]
        inner = [a for a in node.args if isinstance(a, ast.Call)]
        ikw = [k.arg for c in inner for k in c.keywords]
        print("MDP(...) keywords:", kw, "| RewardCfg(...) keywords:", ikw)
        ok = "xi_layout" in kw and "xi_layout" not in ikw and "w_root_vxy" in ikw and "foot_slip_v0" in ikw
print("PLACEMENT", "OK" if ok else "WRONG")
for i, l in enumerate(mdp_src.splitlines()):
    if any(k in l for k in ("_F1_TILT_IN_OBS", "xi_layout", "w_b", "R_att", "so3_exp", "import os", "vxy", "slip2", "foot_slip_v0", "w_root_vxy")):
        print(f"mdp:{i + 1}: {l}")
for i, l in enumerate(train_src.splitlines()):
    if "xi_layout=layout" in l or "w_root_vxy" in l or "foot_slip_v0" in l:
        print(f"train:{i + 1}: {l}")
