from main import *
out=Path('forward4')/sys.argv[1];assert out.parent==Path('forward4');out.mkdir();results={}
for v in [.75,1.4,None]:
    g=LocoGen();name='ramp' if not v else 'exit'+str(v)
    if v:
        g.dance();g.finish(275);i=len(g.frames);base=g.frames[-1]
        for h in range(1,31):
            w=smooth(h/31)**2;g.p-=(1-w)*g.style(v)[2];g.step(v);g.xy[0]-=(1-w)*v/50
            a=g.frames[-1];a[0]=g.xy[0];a[1:]=w*a[1:]+(1-w)*base[1:];a[3:7]/=np.linalg.norm(a[3:7]);g.log[-1]=(-3,g.p,-1,w,w*v)
        for _ in range(250):g.step(v)
    else:
        for u in np.r_[np.full(250,.5),np.linspace(.5,1.5,251)[1:],np.full(250,1.5),np.linspace(1.5,.5,251)[1:],np.full(250,.5)]:g.step(u)
    n=len(g.frames)
    for _ in range(275):g.step(0)
    x=simulate(g);sf=safety(x);st=stop(x,n);m=results[name]=dict(safety=sf,stop=st,platform=[platform(x,n-250,n)])
    if v:
        m['bridge']=abs(x['q'][i:i+50]-x['ref_q'][i:i+50]).max();m['dance_mae']=abs(x['q'][:1016]-x['ref_q'][:1016]).mean()
    else:
        m['platform'].append(platform(x,500,750));m['errors']=[]
        for a in [250,750]:
            cmd=np.convolve(x['log'][a:a+250,0],np.ones(25)/25,'valid');m['errors'].append([max(abs(2*(x[k][a+24:a+250,0]-x[k][a-1:a+225,0])-cmd)) for k in ['ref_root_pos','root_pos']])
    np.savez_compressed(out/(name+'.npz'),**x);print(name,sf,st,m.get('bridge'),m.get('errors'),[p['fail'] for p in m['platform']],flush=True)
    (out/'extra.json').write_text(dump(results))
for row in results.values():
    sf=row['safety'];st=row['stop']
    assert sf['complete'] and not (sf['bad'] or sf['ankle'] or sf['fall']) and sf['tilt']<=.5
    assert not any(p['fail'] for p in row['platform']) and row.get('bridge',0)<=.5 and row.get('dance_mae',0)<=.077
    assert np.max(row.get('errors',[0]))<=.25 and st['delay']<=2 and st['distance']<=1.8 and st['hold']>=3
print('3/3')
