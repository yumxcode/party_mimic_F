"""Read existing s12 traces only. Run from repo root with -B."""
import sys,json,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,'v3/eval')
import suite as S
from f1_gait_metrics import sole_corners, runs_of
p=Path('v3/eval/s12')
m=S.C.Run.build_model(); names=S.S.tables()[0]; ids=[m.joint(n).id for n in names]; lo,hi=m.jnt_range[ids].T
writers={}
def emit(file,**row):
    if file not in writers:
        w=writers[file]=csv.DictWriter(open('v3/diagnose_'+file+'.csv','w'),fieldnames=row); w.writeheader()
    writers[file].writerow(row)
def diamond(q):
    return np.column_stack([q[:,i]+k*q[:,i+1] for i in (4,10) for k in (.68,-.68)])
for r in json.loads((p/'summary.json').read_text())['rows']:
    folder=p/r['id']; tag=r['id'][:9]; session=tag=='session'
    with np.load(folder/'trace.npz') as z:
        x={k:z[k] for k in z.files if k not in ('obs_history','body_R')}
    n=len(x['q']); st=np.vstack((x['qpos'][0],x['sub_state'])); q=st[:,m.jnt_qposadr[ids]]
    np.testing.assert_allclose(q[::4],x['q']); np.testing.assert_allclose(diamond(q)[1:],x['sub_ankle_value'])
    spans=json.loads((p/'schedule.json').read_text()) if session else [dict(lo=0,hi=n,mode=next(iter(r['metrics']))[3:])]
    phase=np.load(p/'session.npz')['phase'] if session else np.arange(n)
    force=np.c_[x['force_l'],x['force_r']]; err=abs(x['q']-x['ref_q'])
    for key,v,l,h,axes,fn in [('ordinary',q,lo,hi,names,lambda y:y),('diamond',diamond(q),np.full(4,-.55),np.full(4,.59),S.C.Run.TENDONS,diamond)]:
        mg=np.minimum(v-l,h-v); assert (mg.min(1)<0).sum()==r['sim'][key]['count']; ref=fn(x['ref_q']); pd=fn(x['target_q'])
        for t,i in zip(*np.where(mg<0)):
            f=max(0,(t-1)//4); j=next(j for j,s in enumerate(spans) if s['lo']<=f<s['hi'])
            emit('limits',clip=tag,span=j,frame=f,phase=phase[f],tick=t,axis=axes[i],value=v[t,i],bound=l[i] if v[t,i]<l[i] else h[i],margin=mg[t,i],ref=ref[f,i],target=pd[f,i],L=force[f,0],R=force[f,1])
    for j,s in enumerate(spans):
        mode=s['mode']; a,b=s['lo'],s['hi']; label=f'{j:02}_{mode}'; met=r['metrics'][label]; key=tag+':'+label
        if mode=='bridge':
            f,i=np.unravel_index(err[a:a+50].argmax(),(50,29)); good=np.convolve((err[a:a+100].max(1)<=.15).astype(int),np.ones(10),'valid'); ok=np.where(good==10)[0]
            print(key,a,f,names[i],round(err[a+f,i],3),met['delay_s'],ok[0]/50 if len(ok) else '-')
        if mode=='ramp':print(key,met)
        if mode not in ('walk','run'):continue
        d=x['ref_root_pos'][b-1,:2]-x['ref_root_pos'][a,:2]; d/=np.linalg.norm(d)
        def speed(k):
            y=x[k][a:b,:2];return (y[75:]-y[50:-25])@d*2
        u,v=speed('ref_root_pos'),speed('root_pos'); assert np.isclose(v.min(),met['v_min'])
        for f,(ur,vr) in enumerate(zip(u,v),a+50):emit('windows',clip=tag,span=j,start=f,phase=phase[f],ref=ur,actual=vr,command=s.get('speed'),bad=int(not .4<vr<2))
        g=json.loads((folder/label/'gates.json').read_text()); stats=[]
        if mode=='run':
            from work.d2.tools import check_motion_f1 as G
            center=np.array([G.FOOT_CORNERS[k] for k in ('left','right')]).mean(1)
            corrected=[]
            for prefix,mask in [('',force>=20),('ref_',S.C.feet(x)['ref_sole_min']<.025)]:
                pos=x[prefix+'foot']+np.einsum('nsij,sj->nsi',x[prefix+'foot_R'],center)
                def drift(y):
                    return np.percentile([100*np.linalg.norm(y[a+c+int(.75*(e-c)),i,:2]-y[a+c+int(.25*(e-c)),i,:2]) for i in range(2) for c,e in runs_of(mask[a:b,i],5)],[50,90])
                np.testing.assert_allclose(drift(x[prefix+'foot']),met[prefix+'drift_cm'])
                corrected.extend(drift(pos))
            print('R6',key,center[0],np.round(corrected,3))
        for file,k in [('reference','gait_reference'),('motion','gait_rollout')]:
            y=g[k];stats.extend([y['speed_mean_mps'],y['slip_mid_drift_cm_p50'],y['slip_mid_drift_cm_p90']]); ds=[]
            if mode!='walk':continue
            z=sole_corners(folder/label/(file+'.npz'))
            for i,side in enumerate(('left','right')):
                foot=z['sole_c'][side][:,:2]; masks=[z['sole_min'][side]<.03]
                if file=='motion':masks.append(force[a:b,i]>=20)
                for h,mask in enumerate(masks):
                    for c,e in runs_of(mask,5):
                        pad=int(np.ceil((e-c)/4)); l,t=c+pad,e-pad
                        if t-l<2:continue
                        drift=np.linalg.norm(foot[t]-foot[l])*100
                        if not h:ds.append(drift)
                        emit('stance',clip=tag,span=j,source=file,force_mask=h,side=side,start=a+c,end_excl=a+e,mid0=a+l,mid1=a+t,drift_cm=drift,load_fraction=(force[a+c:a+e,i]>=20).mean() if file=='motion' else '')
            np.testing.assert_allclose(np.percentile(ds,[50,90]),stats[-2:])
        print(key,np.round([u.min(),u.max(),v.min(),v.max(),v.mean(),*stats],3),met['bad_windows'],len(v),met.get('cadence',''),met.get('ref_cadence',''))
