"""Verify suite record integrity and re-query the raw actor from traces."""
from suite import *
from f1_unified_run import legacy_action
out=BASE/sys.argv[1];doc=json.loads((out/'summary.json').read_text());model=Path(doc['model'])
assert S.sha256(model)==doc['sha256']
op=ort.SessionOptions();op.intra_op_num_threads=1
sess=ort.InferenceSession(str(model),op,providers=['CPUExecutionProvider'])
fixture=dict(np.load(model.with_suffix('.check.npz')));action=fixture.pop('action');got=sess.run(['action'],fixture)[0]
np.testing.assert_allclose(got,action,rtol=1e-4,atol=1e-4)
assert len(doc['rows'])==7
frames=steps=0;peak=0
for r in doc['rows']:
    path=out/r['id']/'trace.npz';assert S.sha256(path)==r['trace_sha']
    x=dict(np.load(path));n=len(x['q']);d,info=S.load_reference(Path(r['reference']))
    C.validate_record(x,r['sim'],info['frames_total']);assert n==len(d['q'])
    assert S.sha256(Path(r['reference']))==r['ref_sha']
    assert r['passed']==all(r['gates'].values())
    np.testing.assert_allclose(x['sub_state'][3::4],x['qpos'][1:],atol=1e-9)
    quats=np.c_[x['root_quat'],x['ref_root_quat']].astype('f')
    for i in range(n):
        hist=quats[np.maximum(0,np.arange(i-9,i+1))]
        pred=legacy_action(sess,x['obs_history'][None,i],hist,d,i)[0]
        peak=max(peak,float(abs(pred-x['actions'][i]).max()))
    frames+=n;steps+=len(x['sub_state'])
assert peak<1e-5
print(dict(frames=frames,steps=steps,peak=peak,fixture=float(abs(got-action).max()),rank=doc['rank']))
