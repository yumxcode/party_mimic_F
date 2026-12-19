from run import *
import multiprocessing as mp
root=Path('v3b/eval/c3')
rows=json.loads((root/'summary.json').read_text())['rows']
spans=json.loads((root/'schedule.json').read_text())
op=s.ort.SessionOptions();op.intra_op_num_threads=op.inter_op_num_threads=1
sess=s.ort.InferenceSession(actor,op,providers=['CPUExecutionProvider'])
def test(p):
    install(p);out=[]
    for i in (3,6,4):
        d,info=s.S.load_reference(Path(rows[i]['reference']));r=[];subs=[]
        s.instrument()(d,None,r,subs,dict(info,fell_at=None,fell_at_s=None),legacy=sess)
        q=np.stack([a['q'] for a in r]);h=np.percentile(abs(q[:,0]-q[:,6]),90)
        margin=min(np.min(a['ankle_margin']) for a in subs)
        if i!=6:
            out.extend([h,margin]);
            if h<.82 or margin<0:break
        else:
            x=np.array([a['root_pos'][0] for a in r]);err=abs(q-d['q'][:len(q)]).max(1);out.append(margin)
            for span in spans:
                a,b=span['lo'],span['hi']
                if span['mode']=='run':
                    v=x[a+50:b];out.append(max(abs(2*(v[25:]-v[:-25])-span['speed']),default=99))
                if span['mode']=='bridge':
                    ok=s.M.runs(err[a:a+60]<=.15,10);out.append(ok[0][0] if ok else 99)
    return list(p),np.round(out,5).tolist()
if __name__=='__main__':
    import itertools
    grid=list(itertools.product([.04,.08,.12],[.05,.1,.15,.2],[0,.3,.6],[0,.2]))
    grid=grid[:24]+list(itertools.product([.04,.1,.16],[-.05,0],[.5,1,1.5],[0,.25]))
    grid+=list(itertools.product([.1,.16],[-.1,-.05],[1.5],[.4,.6,.8],[1,2]))
    grid+=[(.16,-.1,1.5,.8,g) for g in (1.3,1.5,1.7,1.9,2.1,2.3,2.5,2.7)]+[(.16,-.05,1.5,.25,g) for g in (1,1.25,1.5,1.75,2,2.25,2.5,2.75)]
    with mp.get_context('spawn').Pool(6) as pool:
        for result in pool.imap(test,grid[int(sys.argv[1]):int(sys.argv[2])]):
            print(*result,flush=True)
            with open('v3b/control2/search.jsonl','a') as f:print(json.dumps(result),file=f)
