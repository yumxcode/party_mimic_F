"""Run from repository root with -B. No training runtime."""
from pathlib import Path
import os,sys,inspect,tempfile,json,time
import numpy as np
from scipy.spatial.transform import Rotation
BASE=Path('v3b/eval')
sys.path[:0]=['tools','.']
os.environ['PYTHONDONTWRITEBYTECODE']='1'
tempfile.tempdir=str(BASE.resolve())
import f1_unified_command_sim as C
from f1_unified_run import S
import onnxruntime as ort, mujoco
M=C.M

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')

def plan(files,out):
    poses=[]; spans=[]; cmds=[]; phases=[]
    gait={'walk':(40,.78),'run':(34,1.58)}
    lib={}
    for p in files:
        if p.parent.name=='train':
            d,_=S.load_reference(p)
            lib[p.stem.split('_')[0]]=np.c_[d['root_p'],d['root_quat'],d['q']].astype(float)
    dance=lib['charleston']
    rot=Rotation.from_euler('z',-2*np.arctan2(dance[0,6],dance[0,3]))
    dance[:,:3]=rot.apply(dance[:,:3]-np.r_[dance[0,:2],0])
    dance[:,3:7]=(rot*Rotation.from_quat(dance[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
    def sample(mode,f):
        L,_=gait[mode]; t=(f%1)*L;i=int(t)%L
        return (1-t%1)*lib[mode][i]+t%1*lib[mode][(i+1)%L]
    x=y=f=0.;prev=None;speed=0.
    for mode,v in [('walk',.69),('walk',.83),('walk',.74),('run',1.55),('walk',.74),('charleston',0),('run',1.55),('charleston',0),('walk',.69)]:
        if prev and prev!=mode:
            lo=len(poses)
            for h in np.arange(1,31)/31:
                w=h*h*(3-2*h)
                # Fade through a near-stationary dance boundary, not a pre-bridge slowdown.
                if not v:w=1-(1-w)**2
                if not speed:w=w*w
                u=(1-w)*speed+w*v
                f+=sum(weight*vel/np.prod(gait[k]) for k,vel,weight in [(prev,speed,1-w),(mode,v,w)] if vel)
                left=sample(prev,f) if speed else dance[-1].copy()
                right=sample(mode,f) if v else dance[0].copy()
                if not speed:left[1]=0
                b=(1-w)*left+w*right;x+=u/50;b[0]=x;b[1]+=y
                poses.append(b);cmds.append(u);phases.append(-1)
            spans.append(dict(mode='bridge',lo=lo,hi=len(poses)))
        if v:
            L,rate=gait[mode]
            if prev==mode:spans.append(dict(mode='ramp',lo=len(poses),hi=len(poses)+50))
            u=np.r_[np.linspace(speed,v,51)[1:] if prev==mode else [],np.full(175,v)]
            spans.append(dict(mode=mode,lo=len(poses)+len(u)-175,hi=len(poses)+len(u),speed=v))
            for vel in u:
                if poses:x+=vel/50;f+=vel/(rate*L)
                b=sample(mode,f);b[0]=x;b[1]+=y
                poses.append(b);cmds.append(vel);phases.append((f%1)*L)
        else:
            b=dance.copy();b[:,:2]+=[x,y];x,y=b[-1,:2]
            spans.append(dict(mode=mode,lo=len(poses),hi=len(poses)+len(b),speed=0))
            poses.extend(b);cmds.extend(np.zeros(len(b)));phases.extend(range(len(b)))
        prev,speed=mode,v
    a=np.array(poses); a[:,3:7]/=np.linalg.norm(a[:,3:7],axis=1,keepdims=True)
    path=out/'session.npz'
    np.savez(path,fps=50,joint_names=S.tables()[0],body_names=S.tables()[1][:1],joint_pos=a[:,7:],body_pos_w=a[:,None,:3],body_quat_w=a[:,None,3:7],command=cmds,phase=phases)
    write(out/'schedule.json',spans)
    return path,spans,np.array(cmds)

# Keep D2 stepping/sensing verbatim except raw ABI as sole actor and additional substep trace.
def instrument():
    src=inspect.getsource(C.Run.replay)
    for old,new in [('deploy(history, g, *extra)','legacy_action(legacy, history, quat_history, d, f)'),('if legacy is not None:\n            row["legacy_actions"]','if False:\n            row["legacy_actions"]'),('subs.append(dict(time=', 'subs.append(dict(state=data.qpos.copy(),time=')]:
        assert src.count(old)==1; src=src.replace(old,new)
    env=vars(C.Run).copy();exec(src,env);return env['replay']

def simulate(path,folder,sess):
    d,info=S.load_reference(path);sim=dict(info,fell_at=None,fell_at_s=None);rows=[];subs=[]
    t=time.perf_counter();instrument()(d,None,rows,subs,sim,legacy=sess)
    sim['ms_frame']=1000*(time.perf_counter()-t)/len(rows)
    x={k:np.stack([r[k] for r in rows]) for k in rows[0] if k!='goal'}
    x.update({'sub_'+k:np.stack([s[k] for s in subs]) for k in subs[0]})
    x.update(joint_names=np.array(S.tables()[0]),body_names=np.array(S.tables()[1]))
    sim.update(complete=True,frames_played=len(rows));C.validate_record(x,sim,len(d['q']))
    np.savez_compressed(folder/'trace.npz',**x)
    return x,sim

def cadence(q):
    events=[];last=0
    for i,h in enumerate(q[:,0]-q[:,6]):
        if abs(h)>.1 and last!=np.sign(h):
            if last:events.append(i)
            last=np.sign(h)
    return events,50*(len(events)-1)/(events[-1]-events[0]) if len(events)>1 else 0

def runscore(x,s,g,m):
    q=x['q'][s];r=x['ref_q'][s];k=np.percentile(q[:,[3,9]],90,axis=0);h=np.percentile(abs(q[:,0]-q[:,6]),90)
    e,c=cadence(q);er,cr=cadence(r)
    g['R7']=len(e)>=4 and c>=2 and .8*cr<=c<=1.25*cr
    ref=C.feet(x)['ref_sole_min'][s]<.025
    force=np.c_[x['force_l'],x['force_r']][s]>=20
    ev=sorted((a,i) for i in range(2) for a,b in M.runs(force[:,i],3))
    count=[sum(j==i for a,j in ev) for i in range(2)]
    alt=sum(i!=j for (_,i),(_,j) in zip(ev,ev[1:]))/max(1,len(ev)-1)
    duty=force.mean(0);both=force.all(1).mean();f1=2*(force&ref).sum(0)/np.maximum(1,force.sum(0)+ref.sum(0));leg=abs(q[:,:12]-r[:,:12]).mean()
    g['R9']=min(k)>=1.15 and h>=.82 and min(count)>=2 and alt>=.75 and both<=.30 and min(duty)>=.15 and max(duty)<=.72 and min(f1)>=.55 and leg<=.2
    def drift(mask,p):
        ds=[100*np.linalg.norm(p[a+int(.75*(b-a)),i,:2]-p[a+int(.25*(b-a)),i,:2]) for i in range(2) for a,b in M.runs(mask[:,i],5)]
        return np.percentile(ds,[50,90]) if ds else None
    from work.d2.tools import check_motion_f1 as G
    offsets=np.mean([G.FOOT_CORNERS[k] for k in ('left','right')],axis=1)
    def center(prefix):
        return x[prefix+'foot'][s]+np.einsum('nsij,sj->nsi',x[prefix+'foot_R'][s],offsets)
    a=drift(force,center(''));b=drift(ref,center('ref_'));g['R6']=a is not None and b is not None and a[0]<=max(4,2*b[0]) and a[1]<=12
    m.update(knee=k,hip=h,events=e,ref_events=er,cadence=c,ref_cadence=cr,loads=ev,alt=alt,duty=duty,double=both,F1=f1,leg=leg,drift_cm=a,ref_drift_cm=b)

def score(x,sim,spans,cmd,folder,val,base):
    d=M.derived(x);model=C.Run.build_model();ids=[model.joint(n).id for n in S.tables()[0]]
    state=np.vstack([x['qpos'][0],x['sub_state']]);lo,hi=model.jnt_range[ids].T;q=state[:,model.jnt_qposadr[ids]]
    g=dict(no_fall=sim['fell_at'] is None,complete=sim['complete']);metrics={}
    for key,margin in [('ordinary',np.minimum(q-lo,hi-q)),('diamond',np.vstack([x['ankle_margin'][0],x['sub_ankle_margin']]))]:
        bad=np.where(margin.min(1)<0)[0];g[key]=not len(bad)
        sim[key]=dict(min=margin.min(),count=len(bad),first_s=bad[0]/200 if len(bad) else None,per_axis=(margin<0).sum(0))
    for key in ['reference_ankle_margin','target_ankle_margin']:
        z=x[key];sim[key]=dict(min=z.min(),count=(z.min(1)<0).sum())
    sim['mae']=d['joint_error'].mean();sim['root_error']=np.linalg.norm(x['root_pos']-x['ref_root_pos'],axis=1).mean()
    tilt=np.arccos(np.clip(1-2*(state[:,4]**2+state[:,5]**2),-1,1))
    sim['peak_tilt']=tilt.max()
    g['no_fall'] &= bool(tilt.max()<.8 and state[:,2].min()>.25)
    if cmd is not None:g['tilt']=tilt.max()<=.5
    settles=[]
    for j,span in enumerate(spans):
        mode=span['mode'];a,b=span['lo'],span['hi'];s=slice(a,b);label=f'{j:02}_{mode}';m=metrics[label]={};checks={}
        if mode=='bridge':
            err=d['joint_error'][a:a+60].max(1);ok=M.runs(err<=.15,10);delay=ok[0][0]/50 if ok else 99
            settles.append(delay);m.update(peak=err[:50].max(),delay_s=delay);checks.update(peak=m['peak']<=.5,settle=delay<=1)
        elif mode=='ramp':
            v=np.diff(x['root_pos'][a-1:b,0])*50
            m['ramp_max']=abs(np.convolve(v-cmd[a:b],np.ones(25)/25,'valid')).max();checks['ramp']=m['ramp_max']<=.25
        else:
            local=state[4*a:4*b]
            fallen=(local[:,2]<=.25)|(1-2*(local[:,4]**2+local[:,5]**2)<=np.cos(.8))
            pose=M.pose(x,d,a,b,fell=bool(fallen.any()));m['pose']=pose
            pose['max_tilt_rad']=float(tilt[4*a:4*b].max())
            if fallen.any():pose['fell_at']=a+int(np.ceil(np.argmax(fallen)/4))
            checks=C.geometry(x,dict(lo=a,hi=b,label=label),folder,pose,mode)
            checks={k:v for k,v in checks.items() if k!='R4'}
            if val:checks[mode[0].upper()+'2']=pose['body_err_local_m']<=.08
            if mode=='run':runscore(x,s,checks,m)
            if mode=='charleston':
                if cmd is None and folder.name!='m16':base.update(pose)
                if cmd is not None:
                    for key,eps in [('joint_err_rad',.05),('body_err_local_m',.03),('max_tilt_rad',.1)]:checks[key]=pose[key]<=base[key]+eps
            else:
                p=x['ref_root_pos'][s,:2];direction=p[-1]-p[0];direction/=np.linalg.norm(direction)
                def speed(p):return (p[75:]-p[50:-25])@direction*2
                v=speed(x['root_pos'][s,:2]);r=speed(p)
                m.update(v_min=v.min(),v_max=v.max(),v_mean=v.mean(),ref_min=r.min(),ref_max=r.max(),bad_windows=int(((v<=.4)|(v>=2)).sum()))
                checks['speed']=v.min()>.4 and v.max()<2
                if cmd is not None:
                    m.update(cmd=span['speed'],ref_error=abs(r-span['speed']).max(),robot_error=abs(v-span['speed']).max());checks.update(cmd=m['robot_error']<=.2,ref=m['ref_error']<=.1)
        g.update({label+'/'+k:bool(v) for k,v in checks.items()})
    if settles:g['quick']=np.mean(np.array(settles)<=.5)>=.8
    return dict(id=folder.name,sim=sim,metrics=metrics,gates=g,passed=all(g.values()),fraction=np.mean(list(g.values())))

def main():
    model=Path(sys.argv[1]);out=BASE/sys.argv[2]
    assert out.resolve().parent==BASE.resolve();out.mkdir()
    op=ort.SessionOptions();op.intra_op_num_threads=op.inter_op_num_threads=1
    sess=ort.InferenceSession(str(model),op,providers=['CPUExecutionProvider'])
    assert {i.name:i.shape for i in sess.get_inputs()}==dict(proprio=[930],root_quat_hist=[80],ref_joint_pos=[348],ref_root=[84])
    files=[]
    for c in json.load(open('v3b/data/manifest.json'))['clips']:
        p=Path(c['file']);assert S.sha256(p)==c['sha256'];files.append(p)
    assert len(files)==5
    session,schedule,command=plan(files,out);base={};results=[]
    for path in files+[Path('work/d2/m16/charleston.npz'),session]:
        label='m16' if path.parent.name=='m16' else path.stem
        folder=out/label;folder.mkdir();x,sim=simulate(path,folder,sess);mode=path.stem.split('_')[0];val=path.parent.name=='val'
        integrated=path==session
        spans=schedule if integrated else [dict(mode=mode,lo=0,hi=len(x['q']))]
        row=score(x,sim,spans,command if integrated else None,folder,val,base)
        row.update(group='val' if val else mode,reference=str(path),ref_sha=S.sha256(path),trace_sha=S.sha256(folder/'trace.npz'))
        results.append(row);write(folder/'result.json',row);print(label,sim['fell_at'],sim['ordinary']['count'],sim['diamond']['count'],row['fraction'],flush=True)
    groups={k:np.mean([r['fraction'] for r in results if r['group']==k]) for k in ['walk','run','charleston','val','session']}
    rank=[all(r['passed'] for r in results),sum(r['gates']['no_fall'] for r in results),sum(r['gates']['ordinary'] and r['gates']['diamond'] for r in results),min(groups.values()),np.mean(list(groups.values())),-np.mean([r['sim']['mae'] for r in results])]
    write(out/'summary.json',dict(model=str(model),sha256=S.sha256(model),xml=S.XML_SHA,ort=ort.__version__,mj=mujoco.__version__,groups=groups,rank=rank,rows=results))
if __name__=='__main__':main()
