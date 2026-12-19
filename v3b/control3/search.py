from run import *
import multiprocessing as mp,itertools
root=Path('v3b/eval/c4')
row=json.loads((root/'summary.json').read_text())['rows'][-1]
spans=json.loads((root/'schedule.json').read_text())
op=s.ort.SessionOptions();op.intra_op_num_threads=op.inter_op_num_threads=1
sess=s.ort.InferenceSession(actor,op,providers=['CPUExecutionProvider'])
def test(p):
    install((p[3],p[0],1.5,.8,1.5,*p[1:3]));r=[];subs=[];out=[]
    short=json.loads((root/'summary.json').read_text())['rows'][3]
    d,info=s.S.load_reference(Path(short['reference']))
    s.instrument()(d,None,r,subs,dict(info,fell_at=None,fell_at_s=None),legacy=sess)
    h=np.percentile([abs(a['q'][0]-a['q'][6]) for a in r],90)
    if h<.82:return p,[]
    r=[];subs=[]
    d,info=s.S.load_reference(Path(row['reference']))
    s.instrument()(d,None,r,subs,dict(info,fell_at=None,fell_at_s=None),legacy=sess)
    if len(r)!=len(d['q']):return p,[]
    q=np.stack([a['q'] for a in r]);x=np.stack([a['root_pos'] for a in r]);err=abs(q-d['q']).max(1)
    n=next(i for i,v in enumerate(np.linalg.norm(np.diff(d['root_p'][:,:2],axis=0)*50,axis=1)) if v>1)
    with np.load(root/'session/trace.npz') as z:assert np.array_equal(q[:n],z['q'][:n])
    for a in spans:
        i,j=a['lo'],a['hi'];t=np.radians(3)
        if a['mode']=='run':
            v=x[i+50:j,0];out.extend([max(abs(2*(v[25:]-v[:-25])-a['speed'])),np.sum((q[i:j,1]<-t)&(q[i:j,7]>t))])
        if a['mode']=='bridge':
            ok=s.M.runs(err[i:i+60]<=.15,10);out.append(ok[0][0] if ok else 99)
    return p,np.round(out+[h],5).tolist()
if __name__=='__main__':
    grid=list(itertools.product([-.1],[.018,.025,.035],[.1,.2,.3,.4],[.18,.2,.22]))
    with mp.get_context('spawn').Pool(6) as pool:
        for result in pool.imap(test,grid[int(sys.argv[1]):int(sys.argv[2])]):
            print(result,flush=True)
            with open('v3b/control3/hip.jsonl','a') as f:print(json.dumps(result),file=f)
