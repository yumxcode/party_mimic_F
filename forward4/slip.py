from main import *
def slip(x,i):
    p=x['foot'][i:,:,:2];f=np.c_[x['force_l'],x['force_r']][i:];ds=[]
    for k in range(2):
        for a,b in s.M.runs(f[:,k]>=20,3):ds.append(np.linalg.norm(p[a:b,k]-p[a,k],axis=1).max())
    return max(ds,default=0)
if __name__=='__main__':
    for v in (.8,.98,1.2,1.5):
        for j in range(4):
            g=LocoGen();n=250+round(j*.25/g.style(v)[2]);[g.step(u) for u in [v]*n+[0]*275];x=simulate(g);m=stop(x,n);sf=safety(x);old=np.load(f'forward4/eval1/s{v}_{j}.npz');print(v,j,*np.round([slip(old,n),slip(x,n),m['delay'],m['distance'],sf['ordinary'],sf['diamond'],sf['tilt']],3),flush=True)
