import sys,numpy as np,mujoco as mj
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.spatial.transform import Rotation
from pathlib import Path
import check_motion_f1 as g
old,trace,out=sys.argv[1:4]
x=dict(np.load(old));j=x['joint_pos'];q=np.load(trace)['qpos']
m=mj.MjModel.from_xml_path('assets/f1/f1_party.xml');d=mj.MjData(m)
for side,i in [('left',4),('right',10)]:
    b=m.body(g.B(side+'_ankle_roll_link')).id
    err=[]
    for pose in q:
        d.qpos[:]=pose;mj.mj_forward(m,d);R=d.xmat[b].reshape(3,3)
        z=(d.xpos[b]+np.asarray(g.FOOT_CORNERS[side])@R.T)[:,2].min()
        err.append(Rotation.from_matrix(R).as_euler('ZYX')[1:]*np.clip((.07-z)/.04,0,1))
    a=j[:,i:i+2];a-=.65*smooth(np.clip(err,-.24,.24),2,axis=0)
    p,r=a.T; p[:]=np.clip(p,-.442+.68*abs(r),.50-.68*abs(r));a[:]=np.clip(a,-.515,.515)
Path(out).mkdir();np.savez(out+'/charleston.npz',**x)
