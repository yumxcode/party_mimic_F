"""Stage replacement of ankle-center contact with D2 sole-corner tracking."""
import argparse
from pathlib import Path
import shutil


def stage(src, dst):
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns('logs', '__pycache__'))
    p = dst / 'pm/src/partymimic/mdp.py'
    s = p.read_text()
    a = s.index('        if w_contact > 0:\n')
    b = s.index('        if terms:\n', a)
    p.write_text(s[:a] + '''        if w_contact > 0:
            corners = bp.new_tensor([[[-.0967,-.0395,-.0337],[.1071,-.0395,-.0337],[-.0967,.0365,-.0337],[.1071,.0365,-.0337]],
                                     [[-.0967,-.0365,-.0337],[.1071,-.0365,-.0337],[-.0967,.0395,-.0337],[.1071,.0395,-.0337]]])
            def geom(p_, R_, v_, w_):
                d = (R_[...,self.feet,:,:].unsqueeze(-3) @ corners[...,None]).squeeze(-1)
                z = p_[...,self.feet,2,None] + d[...,2] - .002
                v = v_[...,self.feet,:].unsqueeze(-2) + torch.linalg.cross(w_[...,self.feet,:].unsqueeze(-2).expand_as(d), d)
                return z, v
            z, vz = geom(bp, bR, bv, bw)
            rz, rvz = geom(mbp, mbR, mbv, mbw)
            support = torch.sigmoid((.03-rz.amin(-1))/.008)
            ref_near = torch.sigmoid((.015-rz)/.006)
            vxy2 = vz[...,:2].square().sum(-1)
            quiet = torch.exp(-(vxy2*ref_near).sum(-1) / (ref_near.sum(-1).clamp_min(1)*.3**2))
            err_h = ((z-rz)/.035).square().mean(-1)
            err_vz = ((vz[...,2]-rvz[...,2])/.65).square().mean(-1)
            r_contact = torch.exp(-err_h-.25*err_vz) + support*quiet
            r = r + w_contact*r_contact.mean(-1)*CONTROL_DT
''' + s[b:])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path); p.add_argument('dst', type=Path)
    a = p.parse_args(); stage(a.src, a.dst)
