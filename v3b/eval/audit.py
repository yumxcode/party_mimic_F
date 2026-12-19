"""Audit only reference channels of a completed suite; no policy judgments."""
from suite import *

out=BASE/sys.argv[1]
rows=json.loads((out/'summary.json').read_text())['rows']
schedule=json.loads((out/'schedule.json').read_text())
cmd=np.load(out/'session.npz')['command']
report={}
for row in rows:
    name=row['id'];folder=out/name
    if row['group']=='charleston':continue
    trace=np.load(folder/'trace.npz');p=trace['ref_root_pos'][:,:2].astype(float);q=trace['ref_q']
    spans=schedule if name=='session' else [dict(mode=name.split('_')[0],lo=0,hi=len(q))]
    assert spans[0]['lo']==0 and spans[-1]['hi']==len(q)
    for j,span in enumerate(spans):
        mode=span['mode'];a,b=span['lo'],span['hi'];key=f'{j:02}_{mode}'
        assert not j or spans[j-1]['hi']==a
        if mode=='charleston':assert b-a==1016;continue
        r=report[name+'/'+key]={}
        if mode in ('ramp','bridge'):
            u=cmd[a:b];vx=np.diff(p[a-1:b,0])*50
            assert b-a==(30 if mode=='bridge' else 50)
            np.testing.assert_allclose(vx,u,atol=.0002)
            r.update(command=u,vx=vx,max_joint_step=abs(np.diff(q[a-1:b+1],axis=0)).max())
            if mode=='ramp':
                r['errors']=np.convolve(vx-u,np.ones(25)/25,'valid')
                assert max(abs(r['errors']))<=.25
                print(key,len(r['errors']),max(abs(r['errors'])))
            continue
        direction=p[b-1]-p[a];direction/=np.linalg.norm(direction)
        w=(p[a+75:b]-p[a+50:b-25])@direction*2
        assert w.min()>.4 and w.max()<2
        if name=='session':assert max(abs(w-span['speed']))<=.1
        events,hz=cadence(q[a:b]);g=json.loads((folder/key/'gates.json').read_text())['gait_reference']
        r.update(windows=w,hip_events=events,hip_hz=hz,gait_hz=g['cadence_steps_per_s'],apex=g['swing_apex_median_m'])
        if mode=='run':
            assert len(events)>=4 and hz>=2
            r['sole_drift_cm']=row['metrics'][key]['ref_drift_cm']
        print(name,key,len(w),w.min(),w.max(),hz,r['gait_hz'])
write(out/'reference.json',report)
