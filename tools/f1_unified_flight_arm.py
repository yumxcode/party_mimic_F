"""Stage the experimental running sole reward in an isolated copy of the pinned D2 stack."""
import argparse
from pathlib import Path
import shutil

REWARD = '''        if _F1_RUN_FLIGHT_W and self.feet and q.shape[-1] == 29:
            # Marker coordinates are those of the collision spheres in D2 MJCF.
            corners = bp.new_tensor([[[-.0967,-.0395,-.0337],[.1071,-.0395,-.0337],[-.0967,.0365,-.0337],[.1071,.0365,-.0337]],
                                     [[-.0967,-.0365,-.0337],[.1071,-.0365,-.0337],[-.0967,.0395,-.0337],[.1071,.0395,-.0337]]])
            def sole(p_, R_):
                return ((R_[..., self.feet, 2, :].unsqueeze(-2) * corners).sum(-1)
                        + p_[..., self.feet, 2].unsqueeze(-1)).amin(-1) - .002
            flight = (sole(mbp, mbR) > .03).all(-1) & m.f1_run_mask[m.clip_id[f]]
            deficit = ((.03 - sole(bp, bR)).clamp(min=0) / .03).square().mean(-1)
            r = r - _F1_RUN_FLIGHT_W * flight.float() * deficit * CONTROL_DT
'''


def install(src, out):
    shutil.copytree(src, out, symlinks=True, ignore=shutil.ignore_patterns('logs', '__pycache__'))
    root = out / 'pm/src/partymimic'
    def patch(filename, anchor, insert, before=False):
        p = root / filename
        t = p.read_text()
        if t.count(anchor) != 1:
            raise ValueError(f'{filename}: missing or ambiguous anchor')
        p.write_text(t.replace(anchor, insert + anchor if before else anchor + insert))
    patch('mdp.py', '_F1_TILT_IN_OBS =', '_F1_RUN_FLIGHT_W = 1.0\n', before=True)
    patch('mdp.py', '        if w_contact > 0:\n', REWARD, before=True)
    patch('train.py', 'motion = MotionLib.from_dir(args.motion_dir or robot.motion_dir, robot, kin, dev)\n',
          'motion.f1_run_mask = torch.tensor([os.path.basename(x).startswith("run__") for x in motion.names], dtype=torch.bool, device=dev)\n'
          'assert bool(motion.f1_run_mask.any()), "run clips missing"\n'
          'print("geometric flight reward: run clips", int(motion.f1_run_mask.sum()), flush=True)\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path); p.add_argument('out', type=Path)
    a = p.parse_args(); install(a.src, a.out)
