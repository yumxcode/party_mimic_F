import sys,json,copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,'v3b/control3')
import run as c
s=c.s
c.install([.2,-.1,1.5,.8,1.5,.018,.1])
op=s.ort.SessionOptions();op.intra_op_num_threads=op.inter_op_num_threads=1
sess=s.ort.InferenceSession(c.actor,op,providers=['CPUExecutionProvider'])

def load(name):
    d,_=s.S.load_reference(next(Path('v3b/data/train').glob(name+'*.npz')))
    return np.c_[d['root_p'],d['root_quat'],d['q']].astype(float)
D=load('charleston');rot=Rotation.from_euler('z',-2*np.arctan2(D[0,6],D[0,3]))
D[:,:3]=rot.apply(D[:,:3]-np.r_[D[0,:2],0]);D[:,3:7]=(rot*Rotation.from_quat(D[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
stand=D[-1].copy();stand[:2]=0;stand[3:7]=[1,0,0,0]
# Fit low-order joint synergies across all IK cycles, discard root translation.
coef=[]
for key,L in [('walk',40),('run',34)]:
    a=load(key)[:,7:];p=np.arange(len(a))/L
    coef.append(np.exp(-2j*np.pi*np.outer(np.arange(9),p))@a/len(a))

def smooth(t):
    t=np.clip(t,0,1);return t*t*(3-2*t)
class LocoGen:
    def __init__(self,phase=0,bound=.98):
        self.p=phase;self.bound=bound;self.xy=np.zeros(2);self.frames=[];self.log=[];self.old=None;self.preview={}
    def style(self,v):
        r=float(v>=self.bound);b,L=(1.58,34) if r else (.78,40)
        scale=(v/b)**.22 if v else 1
        h=v/(b*L*scale)
        if r and v:h=max(.021,h*1.035)
        elif v:h*=1+.07*smooth((v-.8)/.18)
        return np.array([v,r,h,scale,float(v>0)])
    def step(self,v):
        if not 0<=v<=1.5:raise ValueError('forward cmd outside [0,1.5]')
        if self.old!=v:
            self.ramp=self.old is not None and v>0 and self.old>0 and abs(v-self.old)<.015
            if self.old is not None:
                # Counterfactual continuation: actor cannot preview an unissued command.
                other=copy.copy(self);other.xy=self.xy.copy();other.frames=[self.frames[-1]];other.log=[]
                for _ in range(11):other.step(self.old)
                self.preview[len(self.frames)]=other.stream()
            self.start=self.state.copy() if self.old is not None else self.style(v)
            self.old=v;self.i=0;self.end=self.style(v)
            if not v:self.end[1:4]=self.start[1:4]
        self.i+=1;w=smooth(self.i/(42 if not v else 34))
        self.state=(1-w)*self.start+w*self.end
        if self.ramp and self.i==1:
            self.state=.88*self.start+.12*self.end;self.start=self.state.copy()
        u,r,h,scale,amp=self.state
        if self.frames:self.p+=h*(.55+.45*amp) if amp else 0;self.xy[0]+=u/50
        t=2*np.pi*self.p;z=2*np.exp(1j*t*np.arange(9));z[0]=1
        j=(z@((1-r)*coef[0]+r*coef[1])).real
        # Stride length correction about midstance, compensate at ankle
        for k in [0,6]:
            delta=(scale-1)*(j[k]+.58*j[k+3]);j[k]+=delta;j[k+4]-=.65*delta
        j[15:]*=1+.35*(scale-1)
        a=np.r_[0,(.028-.009*r)*np.cos(t),.563+.002*r+(.009-.027*r)*np.cos(2*t),1,0,0,0,j]
        a=amp*a+(1-amp)*stand;a[:2]+=self.xy
        self.frames.append(a);self.log.append((v,self.p,r,amp,u))
    def dance(self):
        a=D.copy();a[:,:2]+=self.xy;self.frames.extend(a);self.log.extend([(-1,self.p,-1,1,0)]*len(a));self.xy=a[-1,:2].copy()
    def finish(self,n=275):
        for _ in range(n):
            self.frames.append(self.frames[-1].copy());self.log.append((-2,self.p,-1,0,0))
    def stream(self):
        a=np.array(self.frames);rs=s.S.ref.RefStream(maxlen=len(a)+10)
        for b in np.array_split(a,max(1,len(a)//50)):rs.append(b[:,:3],b[:,3:7],b[:,7:])
        return dict(rs.d,root_p=rs.root_p,root_quat=rs.root_quat,q=rs.q)

def simulate(gen,gain=.32):
    d=gen.stream();rows=[];subs=[];info=dict(fell_at=None,fell_at_s=None)
    replay=s.instrument()
    def window(f):
        for i in range(1,12):
            if f+i in gen.preview:
                alt=gen.preview[f+i]
                return {k:np.concatenate([d[k][f:f+i],alt[k][1:13-i]]) for k in ('root_p','root_quat','q')}
    def actor(session,obs,hist,data,f):
        alt=window(f)
        return s.C.Run.legacy_action(session,obs,hist,data if alt is None else alt,f if alt is None else 0)
    replay.__globals__['legacy_action']=actor
    def brake(raw,row,velocity,*args):
        alt=window(len(rows))
        if alt is not None:
            p=alt['root_p'];velocity=50*(p[1]-p[0]);args=(alt['q'][0],alt['q'][2],50*(p[5]-p[4]),*args[3:])
        u=c.control(raw,row,velocity,*args)
        v,_,_,amp,_=gen.log[len(rows)]
        if v==0:
            u[[0,6]]+=gain*(1-amp)*np.clip(velocity[0]-row['qvel'][0],-.8,.8)
        return u
    replay.__globals__['control']=brake
    replay(d,None,rows,subs,info,legacy=sess)
    x={k:np.stack([a[k] for a in rows]) for k in rows[0] if k!='goal'}
    x.update({'sub_'+k:np.stack([a[k] for a in subs]) for k in subs[0]});x['log']=np.array(gen.log)
    return x

def safety(x):
    st=np.vstack([x['qpos'][0],x['sub_state']]);q=st[:,c.model.jnt_qposadr[[c.model.joint(n).id for n in s.S.tables()[0]]]]
    m=np.minimum(q-c.lo,c.hi-q).min(1);d=np.vstack([x['ankle_margin'][0],x['sub_ankle_margin']]).min(1)
    tilt=np.arccos(np.clip(1-2*(st[:,4]**2+st[:,5]**2),-1,1)).max()
    return dict(ordinary=m.min(),diamond=d.min(),bad=(m<0).sum(),ankle=(d<0).sum(),tilt=tilt,fall=tilt>=.8 or st[:,2].min()<=.25,complete=len(st)==4*len(x['log'])-3)

def platform(x,a,b):
    sl=slice(a+75,b-15);v,_,r,*_=x['log'][b-1];g={};m={};s.runscore(x,sl,g,m)
    if not r:
        z=s.C.feet(x)['sole_min'][sl];g=dict(R6=g['R6'],walk=len(m['events'])>=3 and min(sum(j==k for _,j in m['loads']) for k in range(2))>=2 and m['alt']>=.75 and np.percentile(z,95,axis=0).min()>=.03 and (z>.025).all(1).mean()<=.03)
    p=x['root_pos'][sl,0];y=x['ref_root_pos'][sl,0];u=2*(p[25:]-p[:-25]);w=2*(y[25:]-y[:-25]);mae=abs(x['q'][sl]-x['ref_q'][sl]).mean()
    g.update(mean=abs(u.mean()-v)<=.12,peak=max(abs(u-v))<=.2,ref=max(abs(w-v))<=.1,pose=mae<=.1)
    return dict(cmd=v,run=r,ref=w.mean(),actual=u.mean(),peak=max(abs(u-v)),tracking=(u-w).mean(),mae=mae,fail=[k for k in g if not g[k]],gait=m)

def stop(x,i):
    p=x['root_pos'][:,:2];u=np.linalg.norm(p[10:]-p[:-10],axis=1)*5;feet=(np.c_[x['force_l'],x['force_r']]>=20).all(1)
    for j in range(i,len(p)-150):
        speed=u[j-10:];drift=np.linalg.norm(p[j:]-p[j],axis=1).max();both=feet[j:].mean()
        if speed.max()<=.08 and drift<=.06 and both>=.9:break
    else:j=len(p)-151
    return dict(phase=x['log'][i-1,1]%1,delay=(j-i)/50,distance=np.linalg.norm(p[j]-p[i]),hold=(len(p)-1-j)/50,drift=drift,maxspeed=speed.max(),mean=speed.mean(),both=both)

def dump(obj):return json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        v=float(arg);gen=LocoGen(bound=0 if v<0 else 2)
        for cmd in [abs(v)]*250+[0]*275:gen.step(cmd)
        x=simulate(gen);m=platform(x,0,250);st=stop(x,250);sf=safety(x)
        print(arg,m['fail'],np.round([m['actual'],m['peak'],m['gait']['hip'],sf['ordinary'],sf['diamond'],sf['tilt'],*st.values()],3),flush=True)
