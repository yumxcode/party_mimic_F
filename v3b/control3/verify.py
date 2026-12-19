"""Recompute the shared PD layer independently of replay instrumentation."""
from run import s, control, Path, sys, np, json
out=s.BASE/sys.argv[1]
config=json.loads((out/'control.json').read_text())
assert config['source']==s.S.sha256(Path(__file__).with_name('run.py'))
rows=json.loads((out/'summary.json').read_text())['rows']
assert len(rows)==7
for r in rows:
    path=out/r['id']/'trace.npz'
    assert s.S.sha256(path)==r['trace_sha']
    with np.load(path) as x:
        p=x['ref_root_pos']; vel=50*np.diff(p,axis=0,append=p[-1:])
        obs={k:x[k] for k in ('q','qd','foot','foot_R','qvel')}
        ref=x['ref_q']
        pred=np.stack([control(raw,{k:a[i] for k,a in obs.items()},vel[i],ref[i],ref[min(i+2,len(ref)-1)],vel[i+4 if i+5<len(ref) else i],*config['params']) for i,raw in enumerate(x['target_q'])])
        np.testing.assert_array_equal(pred,x['applied_target_q'])
        print(r['id'],len(pred),'exact')
