"""Read-only reference audit. From root: .venv311/bin/python -B -m v3.feasibility"""
import json, hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from v3.eval import suite as S
from f1_gait_metrics import gait_metrics, sole_corners
from f1_unified_fixed_gates import THRESH as T

base=Path('v3/eval/s12')
model=S.C.Run.build_model(); data=mj.MjData(model)
missing=[]; total=0
for folder in sorted(p for p in base.iterdir() if p.is_dir()):
    row=json.loads((folder/'result.json').read_text()); path=Path(row['reference'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['ref_sha']
    ref,_=S.S.load_reference(path)
    with np.load(folder/'trace.npz') as z:
        x={k:z[k] for k in z.files if k.startswith('ref_') or k.endswith('_names')}
    for k in ('q','root_p','root_quat'):
        np.testing.assert_array_equal(ref[k],x['ref_'+('root_pos' if k=='root_p' else k)])
    bids=[model.body(n).id for n in x['body_names']]
    adr=[model.joint(n).qposadr[0] for n in x['joint_names']]
    session=folder.name=='session'
    spans=json.loads((base/'schedule.json').read_text()) if session else [dict(lo=0,hi=len(ref['q']),mode=next(iter(row['metrics']))[3:])]
    for j,span in enumerate(spans):
        mode=span['mode']; label=f'{j:02}_{mode}'; s=slice(span['lo'],span['hi'])
        if mode in ('bridge','ramp'):continue
        total+=1; q=x['ref_q'][s].astype(float); n=len(q); p=x['ref_root_pos'][s]; quat=x['ref_root_quat'][s]
        tag=label if session else folder.name[:9]
        e=np.c_[-q[:,1],q[:,7]]-np.deg2rad(3); cost=e.min(1).clip(0)
        low=np.sort(cost)[:n-int(n*.03)].sum()/n
        y=q.copy(); idx=np.flatnonzero(cost>0); side=e[idx].argmin(1)
        y[idx,1+6*side]=(2*side-1)*np.deg2rad(2.99)
        if session and mode=='run':
            y[155:160,::6][:,:2]=q[160,[0,6]]
        err=[]
        for i in range(n):
            data.qpos[:7]=np.r_[p[i],quat[i]]; data.qpos[adr]=y[i]; mj.mj_forward(model,data)
            err.append(np.linalg.norm(data.xpos[bids]-x['ref_p'][s][i],axis=1).mean())
        print(tag,'both/lb29/lb12/w29/w12/mm',len(idx),*(round(a,6) for a in (low/29,low/12,abs(y-q).mean(),abs(y[:,:12]-q[:,:12]).mean(),1000*np.mean(err))))
        assert np.mean(err)<.05 and abs(y[:,:12]-q[:,:12]).mean()<.2 and not ((y[:,1]<-np.pi/60)&(y[:,7]>np.pi/60)).any()
        if mode=='charleston':continue
        file=folder/label/'reference.npz'
        with np.load(file) as z:
            for k,v in [('joint_pos',q),('body_pos_w',p[:,None]),('body_quat_w',quat[:,None])]:np.testing.assert_array_equal(z[k],v)
        g=gait_metrics(file); stored=json.loads((file.parent/'gates.json').read_text())['gait_reference']
        for k in ('speed_mean_mps','cadence_steps_per_s','swing_apex_median_m','roll_excursion_deg','slip_mid_drift_cm_p50'):assert stored[k]==g[k]
        v=g['speed_mean_mps']; u=span['speed'] if session else np.clip(v,.42,1.95)
        assert .4<u<2 and (v<T['speed_min_ref'] or abs(v-u)<=max(T['speed_abs_mps'],T['speed_rel']*v))
        d=p[-1,:2]-p[0,:2]; w=(p[75:,:2]-p[50:-25,:2])@(d/np.linalg.norm(d))*2
        print(' v,u,ref range',*(round(float(a),9) for a in (v,u,w.min(),w.max())))
        if session:assert abs(w-u).max()<=.1 and row['gates'][label+'/ref']
        if mode=='walk':
            b=g['swing_apex_median_m'];assert g['cadence_steps_per_s']>0 and g['roll_excursion_deg']>0 and np.isfinite(g['slip_mid_drift_cm_p50'])
            if b is None:
                missing.append(tag); assert not row['gates'][label+'/W7']
                for z in sole_corners(file,.03)['sole_min'].values():print(' noncontact',np.flatnonzero(z>=.03),z.max())
            else:assert b*1000*T['clear_ratio'][1]>=T['clear_walk_mm']
        else:
            events,c=S.cadence(q);m=row['metrics'][label];assert c==m['ref_cadence'] and m['ref_drift_cm'] is not None
            print(' run',events,c,m['F1'],m['duty'],m['double'],m['alt'],row['gates'][label+'/R9'])
            ee,cc=S.cadence(y); print(' witness',ee,cc)
            assert len(ee)>=4 and cc>=2 and .8*c<=cc<=1.25*c
assert total==20 and missing==['walk_ef7b']
