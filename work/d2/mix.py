import numpy as np,sys,pathlib
x=dict(np.load('ref6/charleston.npz'));j=x['joint_pos'];a=np.load('r1/charleston.npz')['joint_pos']
name,k,b,h=sys.argv[1:];j[:,5]+=float(k)*(a[:,5]-j[:,5]);j[:,4]+=float(h)*(a[:,4]-j[:,4])+float(b)*np.exp(-.5*((np.arange(len(j))-488)/7)**2)
x['body_pos_w'][:,0,2]+=.019*np.exp(-.5*((np.arange(len(j))-488)/10)**2)
j[:,5]=np.clip(j[:,5],-.518,.518)
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
import sys
sys.path.insert(0,'tools')
import check_motion_f1 as g
m=mj.MjModel.from_xml_path('assets/f1/f1_party.xml');d=mj.MjData(m);b=m.body(g.B('left_ankle_roll_link')).id
corr=[]
for n in range(len(j)):
 d.qpos[:]=np.r_[x['body_pos_w'][n,0],x['body_quat_w'][n,0],j[n]];mj.mj_forward(m,d);R=d.xmat[b].reshape(3,3)
 z=(d.xpos[b]+np.asarray(g.FOOT_CORNERS['left'])@R.T)[:,2].min()
 ang=Rotation.from_matrix(R).as_euler('ZYX')[1:];corr.append((ang-np.clip(ang,[-.145,-.105],[.145,.105]))*np.clip((.05-z)/.02,0,1))
j[:,4:6]-=gaussian_filter1d(np.clip(corr,-.045,.045),1.5,axis=0)
for i in [4,10]:
 p,r=j[:,i:i+2].T;p[:]=np.clip(p,-.519+.68*abs(r),np.minimum(.521,.559-.68*abs(r)))
pathlib.Path(name).mkdir();np.savez(name+'/charleston.npz',**x)
