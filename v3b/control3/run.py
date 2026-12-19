"""Shared residual at the PD boundary; no action/history replacement."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0,'v3b/eval')
import suite as s

model=s.C.Run.build_model()
lo,hi=model.jnt_range[[model.joint(n).id for n in s.S.tables()[0]]].T
actor='v3b/models/b8.onnx'

def control(raw,row,velocity,r,future,next_v,hip,excursion,track,lead,slow,bias,feedback):
    level,brake,width,extra=1.4,5,.015,.75
    q,v=row['q'],row['qd']
    u=raw.copy()
    speed=np.linalg.norm(velocity[:2])
    # At low translation speed suppress sole inclination near the floor.
    gain=level*np.clip((1.-speed)/.45,0,1)
    mid=np.clip((1.3-speed)/.4,0,1)*np.clip((speed-.45)/.25,0,1)
    gain+=extra*mid
    for i,j in enumerate((4,10)):
        x,y=row['foot_R'][i,2,:2]
        w=gain*np.clip((.16-row['foot'][i,2])/.06,0,1)
        u[j]+=w*x
        u[j+1]-=w*y
    # Increase sagittal excursion under fast reference motion.
    amp=hip*np.clip((speed-1.)/.4,0,1)*(v[0]-v[6])*.1
    fast=np.clip((speed-1.)/.4,0,1)
    amp+=fast*excursion*(r[0]-r[6])
    u+=fast*(track*(r-q)+lead*(future-r))
    decel=np.clip((speed-np.linalg.norm(next_v[:2])-.02)/.08,0,1)
    u+=slow*fast*decel*(r-q+.6*(future-r))
    spread=width*mid+bias*fast
    error=speed-np.dot(row['qvel'][:2],velocity[:2])/max(speed,.01)
    # Common pitch correction for fore-aft foot placement
    pitch=fast*feedback*np.clip(error,-.35,.35)
    u[0]+=pitch
    u[6]+=pitch
    u[1]+=spread
    u[7]-=spread
    u[0]+=amp
    u[6]-=amp
    p=q+.025*v
    u+=np.clip(3*(np.clip(p,lo+.045,hi-.045)-p),-.3,.3)
    for j in (4,10):
        for sign in (-.68,.68):
            z=p[j]+sign*p[j+1]
            b=brake*(min(.52,max(-.415,z))-z)
            u[j]+=b*.65
            u[j+1]+=sign*b
    return u

def install(params):
    # Use frozen suite instrumentation itself; capture its exec source.
    import types
    def capture(code,env):
        old='target = raw.copy()'
        assert code.count(old)==1
        env.update(control=control,params=params)
        exec(code.replace(old,"target = control(raw,row,50*(d['root_p'][min(f+1,frames_total-1)]-p),d['q'][f],d['q'][min(f+2,frames_total-1)],50*(d['root_p'][min(f+5,frames_total-1)]-d['root_p'][min(f+4,frames_total-1)]) if f+5<frames_total else 50*(d['root_p'][min(f+1,frames_total-1)]-p),*params)"),env)
    s.instrument=lambda: types.FunctionType(original.__code__,dict(original.__globals__,exec=capture))()
original=s.instrument

def trial(params,rows):
    install(params)
    op=s.ort.SessionOptions();op.intra_op_num_threads=op.inter_op_num_threads=1
    sess=s.ort.InferenceSession(actor,op,providers=['CPUExecutionProvider'])
    for idx in rows:
        path=Path(json.loads(Path('v3b/eval/b8/summary.json').read_text())['rows'][idx]['reference'])
        d,info=s.S.load_reference(path);r=[];subs=[]
        s.instrument()(d,None,r,subs,dict(info,fell_at=None,fell_at_s=None),legacy=sess)
        x={k:np.stack([a[k] for a in r]) for k in r[0] if k!='goal'}
        q=np.stack([a['state'] for a in subs])[:,model.jnt_qposadr[[model.joint(n).id for n in s.S.tables()[0]]]]
        z=s.C.feet(x)['sole_min'];flat=[]
        for i in range(2):
            mask=np.zeros(len(r),bool)
            for a,b in s.M.runs(z[:,i]<.03,8):mask[a:b]=True
            flat.append(np.mean((abs(x['foot_R'][mask,i,2,:2])<[.174,.139]).all(1)))
        print(params,idx,np.round([np.minimum(q-lo,hi-q).min(),np.min([a['ankle_margin'] for a in subs]),*flat,np.percentile(abs(q[:,0]-q[:,6]),90),np.mean(abs(x['q']-x['ref_q'])),max(x['tilt'])],4),flush=True)

if __name__=='__main__':
    params=tuple(map(float,sys.argv[2:9]))
    if sys.argv[1]=='trial':trial(params,map(int,sys.argv[9:]))
    else:
        name=sys.argv[1];assert name.startswith('c') and name.isalnum()
        install(params);sys.argv=['suite',actor,name];s.main()
        s.write(s.BASE/name/'control.json',dict(params=params,source=s.S.sha256(Path(__file__))))
