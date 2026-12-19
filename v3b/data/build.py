import sys,json,shutil,tempfile
from pathlib import Path as P
import numpy as np, mujoco as mj, scipy
from scipy.ndimage import gaussian_filter1d
sys.path[:0]=['.','tools']
from v3.eval import suite as S
import f1_unified_data as U
from f1_gait_metrics import gait_metrics
out=P('v3b/data');tempfile.tempdir=str(out.resolve())
old=json.loads(P('v3/data/manifest.json').read_text());names=old['joints']
model=S.C.Run.build_model();d=mj.MjData(model)
assert names==[model.joint(i).name for i in range(1,30)]
lo,hi,vmax=np.array([json.loads(P('assets/f1/f1_urdf_limits.json').read_text())[n] for n in names]).T
lo=np.maximum(lo,model.jnt_range[1:,0]);hi=np.minimum(hi,model.jnt_range[1:,1])

def retarget(raw,run):
    # fit frequency & phase from hip difference; left hip forward at -pi/2
    h=raw[:,0]-raw[:,6];h-=h.mean();t=np.arange(len(h))
    f=np.linspace(*((1,1.75) if run else (.35,.95)),601)
    a=np.exp(-2j*np.pi*f[:,None]*t/50)@h;i=abs(a).argmax()
    freq=f[i];phi=2*np.pi*freq*t/50+np.angle(a[i])+np.pi/2
    def basis(x):return np.array([1+0*x,np.sin(x),np.cos(x),np.sin(2*x),np.cos(2*x)]).T
    coef=np.linalg.lstsq(basis(phi),raw,rcond=None)[0]
    L=34 if run else 40;speed=1.58 if run else .78
    t=np.arange(L*(5 if run else 6));phase=t*2*np.pi/L
    j=np.clip(basis(phase)@coef,lo+.12,hi-.12);j[:,12:15]*=.65
    sway=(.019 if run else .028)*np.cos(phase)
    z=(.565-.018*np.cos(2*phase)) if run else (.563+.009*np.cos(2*phase))
    p=np.c_[t*speed/50,sway,z];q=np.zeros((len(t),4));q[:,0]=1
    for k in range(2):
        u=(t+k*L/2+L/2)%L-L/2
        stance=4 if run else 10
        b=np.clip((abs(u)-stance)/(L/2-stance),0,1)
        x=speed/50*np.sign(u)*(-abs(u)+L/2*b*b*(3-2*b))
        lift=np.sin(b*np.pi/2)**2
        if run:
            x+=.058*lift*(1-np.sin(phase+k*np.pi)*.5)-.105*np.sign(u)*np.sin(np.pi*b)**2
            lift=lift**.51
        height=(.063 if run else .074)+.012*(np.percentile(raw[:,3+6*k],90)-1)
        y=-sway;roll=np.arctan2(y,z-.037-height*lift)
        dist=np.hypot(z-.037-height*lift,y)
        side=['left','right'][k];ids=[model.geom(side+'_ankle_roll_sphere'+str(i)).id for i in range(4)]
        for it in range(6):
            knee=np.arccos(np.clip((dist**2+x*x-.236**2-.33**2)/(2*.236*.33),-1,1))
            hip=-np.arctan2(x,dist)-np.arctan2(.33*np.sin(knee),.236+.33*np.cos(knee))
            pitch=np.clip(.012*u-hip-knee+(-.16*(u<0)*np.sin(np.pi*b)**2 if run else 0),-.425,.42)
            pitch=gaussian_filter1d(pitch,1.2,mode='wrap')
            j[:,6*k:6*k+6]=np.c_[hip,roll,u*0,knee,pitch,-roll]
            for i,row in enumerate(np.c_[p,q,j][:L]):
                d.qpos[:]=row;mj.mj_forward(model,d)
                dist[i::L]+=.67*(d.geom_xpos[ids,2].min()-.003-height*lift[i])
                roll[i::L]+=((1-2*k)*.156-d.body(side+'_ankle_roll').xpos[1])/.5
    return p,q,j,dict(period=L,hz=freq,phase=phi[0],speed=speed)

def selected():
    for c in old['clips']:
        if c['group'][:3] not in ('ecf','1df','aa6','da6','cha'):continue
        path=P(c['source']);assert U.sha256(path)==c['source_sha256']
        p,q,j,n,hz=U.decode_motion(path);assert hz==50
        raw=j[slice(*c['interval'])][:,[n.index(i) for i in names]]
        yield c,raw

def audit(path,cat,tmp):
    v,_=S.S.load_reference(path);p,q,j=v['root_p'],v['root_quat'],v['q'];n=len(j)
    ids=[model.body(i+'_ankle_roll').id for i in ('left','right')]
    f=[];r=[]
    for row in np.c_[p,q,j]:
        d.qpos[:]=row;mj.mj_forward(model,d);f.append(d.xpos[ids]);r.append(d.xmat[ids])
    data=dict(q=j,root_pos=p,root_quat=q,foot=np.array(f),foot_R=np.array(r).reshape(n,2,3,3))
    x=dict(data,**{'ref_'+k:a for k,a in data.items()},joint_names=np.array(names),body_names=np.array(['base_link']))
    h=S.C.feet(x)['sole_min'];mask=h<.025
    sim=dict(frames_total=n,frames_played=n,success=True,fell_at=None,min_base_z=float(p[:,2].min()),max_tilt_rad=float(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)).max()),body_err_local_m=0.,joint_err_rad=0.)
    label=path.stem
    gates=S.C.geometry(x,dict(lo=0,hi=n,label=label),tmp,sim,cat)
    result=json.loads((tmp/label/'gates.json').read_text());g=result['gait_reference']
    margin=np.minimum(j-lo,hi-j).min(0);vel=abs(np.diff(j,axis=0)).max(0)*50/vmax
    z,diamond,_=U.diamond_margins(j,names)
    post=dict(limit=margin.min(),velocity=vel.max(),diamond=diamond.min(),floor=h.min(),contact=mask.mean(0),forward=np.median(np.diff(p[:,0])*50),flight=g['flight_pct']/100)
    evidence=dict(post=post,gait=g,ordinary=margin,velocity=vel,diamond=diamond.min(0),physical=np.minimum(z+.55,.59-z).min(0),flat_pct=result['flat_pct'],adduct_pct=result['adduct_pct'],self_geometry=dict(gates),root=sim)
    if cat=='charleston':return evidence
    direction=p[-1,:2]-p[0,:2];direction/=np.linalg.norm(direction)
    w=(p[75:,:2]-p[50:-25,:2])@direction*2;evidence.update(windows=w,vmin=w.min(),vmax=w.max())
    run=cat=='run';checks=dict(gates)
    if run:
        checks.pop('R4');m={};x.update(force_l=mask[:,0]*30,force_r=mask[:,1]*30)
        S.runscore(x,slice(None),checks,m);evidence['run_geometry_proxy']=m
        print(m['hip'],m['knee'],m['cadence'],m['ref_drift_cm'],m['double'])
    print(path.name,checks,post,g['slip_mid_drift_cm_p90'],result['flat_pct'])
    assert all(checks.values()) and result['adduct_pct']==0
    assert np.max(abs(w-(1.58 if run else .78)))<.01 and h.min()>-.002
    assert margin.min()>.05 and diamond.min()>.035 and vel.max()<.9
    if run:assert m['cadence']>2.25 and m['hip']>.86 and min(m['knee'])>1.2 and m['ref_drift_cm'][1]<6
    else:assert g['swing_apex_median_m']>.05 and g['slip_mid_drift_cm_p90']<3
    return evidence

def dump(path,data):path.write_text(json.dumps(data,default=lambda a:a.tolist(),allow_nan=False,indent=2)+'\n')

def main():
    clips=[];proof={};seen=set()
    with tempfile.TemporaryDirectory() as folder:
        for c,r in selected():
            cat=c['category'];dest=out/c['split']/P(c['file']).name;path=P(folder)/dest.name
            assert not seen.intersection(c['aliases']);seen.update(c['aliases'])
            if cat=='charleston':
                shutil.copyfile(c['source'],path);assert U.sha256(path)==c['sha256'] and len(r)==1016
            else:
                p,q,j,fit=retarget(r,cat=='run');U.write_motion(path,p,q,j,names,50,c['source'])
                c.update(frames=len(j),fit=fit,z_edit=None)
            e=audit(path,cat,P(folder));proof[path.stem]=e
            c.update(file=str(dest),sha256=U.sha256(path),post=e['post']);clips.append(c)
        assert len(clips)==5
        for c in clips:
            dest=P(c['file']);dest.parent.mkdir(exist_ok=True);shutil.copyfile(P(folder)/dest.name,dest)
    dump(out/'audit.json',proof)
    paths=[P(__file__).relative_to(P.cwd()),out/'audit.json',P('v3/data/manifest.json'),P('v3/eval/suite.py'),P('tools/f1_gait_metrics.py'),P('tools/f1_unified_data.py'),P('tools/f1_unified_command_sim.py'),P('tools/f1_unified_fixed_gates.py'),P('work/d2/tools/check_motion_f1.py'),P('assets/f1/f1_party.xml'),P('assets/f1/f1_urdf_limits.json')]
    dump(out/'manifest.json',dict(joints=names,clips=clips,tools={str(path):U.sha256(path) for path in paths},versions=dict(numpy=np.__version__,scipy=scipy.__version__,mujoco=mj.__version__)))
if __name__=='__main__':main()
