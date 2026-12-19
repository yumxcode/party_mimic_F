from main import *
import hashlib
out=Path('forward4')/sys.argv[1];assert out.parent==Path('forward4');out.mkdir()
results={}
def test(name,seq,phase=0):
    gen=LocoGen(phase);segments=[];dance=[];edges=[];at=None
    for v,n in seq:
        a=len(gen.frames)
        if v=='dance':
            if a:
                edges.append(a)
                # Scheduled transition to dance start, not a zero command.
                for i in range(1,31):
                    gen.step(gen.old);w=1-(1-smooth(i/31))**2
                    gen.xy[0]-=gen.old*w/50
                    b=gen.frames[-1];b[0]=gen.xy[0];b[1:]=(1-w)*b[1:]+w*D[0,1:];b[3:7]/=np.linalg.norm(b[3:7]);gen.log[-1]=(-3,gen.p,-1,w,gen.old*(1-w))
            dance.append(len(gen.frames));gen.dance();at=len(gen.frames);gen.finish();continue
        if not v:at=a
        else:segments.append((a,a+n))
        for _ in range(n):gen.step(v)
    x=simulate(gen);sf=safety(x);fail=[]
    if sf['bad'] or sf['ankle'] or sf['fall'] or not sf['complete'] or sf['tilt']>.5:fail.append('safety')
    rows=[platform(x,a,b) for a,b in segments];fail.extend(k for m in rows for k in m['fail'])
    stops=stop(x,at) if at else None
    if at and (stops['delay']>2 or stops['distance']>1.8 or stops['hold']<3 or stops['maxspeed']>.08 or stops['both']<.9 or stops['drift']>.06):fail.append('stop')
    responses=[]
    for a,b in segments[1:]:
        v=gen.log[a][0];sign=np.sign(v-gen.log[a-1][0]);m={}
        for key in ('ref_root_pos','root_pos'):
            y=x[key][:,0];u=2*(y[a:b-15]-y[a-25:b-40]);delay=np.flatnonzero(abs(u-v)>.20);t=(delay[-1]+1)/50 if len(delay) else 0;peak=max(0,max(sign*(u-v)))
            m[key]=dict(delay=t,overshoot=peak)
            if t>2 or peak>.25:fail.append('response')
        responses.append(m)
    err=abs(x['q']-x['ref_q']);dm=[]
    for a in dance:
        z=slice(a,a+1016);dm.append(dict(start=a,mae=err[z].mean(),tilt=x['tilt'][z].max(),frames=len(err[z])))
        if dm[-1]['mae']>.077 or len(err[z])!=1016:fail.append('dance')
    m=dict(fail=fail,safety=sf,platform=rows,response=responses,stop=stops,dance=dm,bridges=[err[i:i+50].max() for i in edges],segments=segments,at=at,phase=phase,frames=len(gen.frames))
    for key in ['target_ankle_margin','applied_target_ankle_margin','reference_ankle_margin']:sf[key]=[x[key].min(),(x[key].min(1)<0).sum()]
    results[name]=m;print(name,fail,round(sf['diamond'],4),stops and stops['delay'],responses and dump(responses),flush=True)
    np.savez_compressed(out/(name+'.npz'),**{k:x[k] for k in ('qpos','sub_state','sub_ankle_margin','root_pos','ref_root_pos','q','ref_q','log','actions','applied_target_q','force_l','force_r','foot','foot_R','ref_foot','ref_foot_R','qvel')})
    (out/'results.json').write_text(dump(results))

test('dance',[('dance',0)])
test('session',[(.75,250),(1.45,250),(.75,250),('dance',0)])
test('edge',[(.97,250),(.99,250),(.97,250),(0,275)])
test('span',[(.5,250),(1.5,250),(.5,250),(0,275)])
test('runDance',[(1.4,250),('dance',0)])
for v in [.5,.8,.98,1.2,1.5]:
    for j in range(4):test(f's{v}_{j}',[(v,250+round(j*.25/LocoGen().style(v)[2])),(0,275)])
for v in sorted(set([i/100 for i in range(50,151,5)]+[.97,.98,.99,.637,1.413])):test(f'v{v}',[(v,250)])
print('failed',[(k,v['fail']) for k,v in results.items() if v['fail']]);assert not any(v['fail'] for v in results.values())
