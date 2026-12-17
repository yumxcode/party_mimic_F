"""CPU Torch policy from the trusted native F1 checkpoint, not ONNX weights.
Set PYTHONPATH to PartyMimic/src and PartyMimic/tools; run from PartyMimic.
Use --factory charles_actor:load in f1_charleston.py.
"""
import os
from pathlib import Path


def load(path):
    import export_deploy_onnx as e
    e.networks.AMP_DTYPE = None
    pi, args = e.load(str(path))
    if args.get('robot') != 'f1' or args.get('interface', 'joint') != 'joint':
        raise ValueError('Expected trained F1 joint policy')
    spec = e.SPEC
    kin = e.Kinematics(spec, 'cpu')
    root = Path(os.environ.get('MOTION_DIR') or args['motion_dir'])
    files = sorted(root.glob(spec.motion_glob))[:8]
    loader = spec.load_motion
    if not files:
        files, loader = sorted(root.glob('*.npz'))[:8], e.load_npz
    if not files or len(spec.joint_names) != 29:
        raise ValueError('Missing training motion library or invalid F1 spec')
    motion = e.MotionLib(list(map(str, files)), kin, 'cpu', loader)
    err = args.get('obs_err', 'none')
    motion.set_interface('joint', spec.tracked_bodies, err)
    return e.DeployBlink(pi, args['hist'], args['goal_frames'], 29, err,
                         kin, motion.kp, spec.default_joint_pos_list()).cpu().eval()
