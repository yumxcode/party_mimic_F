import json,sys,collections,hashlib
from pathlib import Path as P
import numpy as np, mujoco as mj
from scipy.spatial.transform import Rotation as R
sys.path.insert(0,'tools')
import f1_unified_data as u
out=P('v3/data'); base=P('docs/f1_unified_data'); root=P('work/UMR/umr_data')
load=lambda x:json.loads((base/(x+'.json')).read_text())
s=load('full-audit-inventory')['sources']; tree={l.split('\t')[1][9:]:l.split()[2] for l in (base/'umr-tree.tsv').read_text().splitlines()}
model=mj.MjModel.from_xml_path('assets/f1/f1_party.xml'); d=mj.MjData(model)
names=[model.joint(i).name for i in range(1,30)]
limits=json.loads(P('assets/f1/f1_urdf_limits.json').read_text());lo,hi,vmax=np.array([limits[n] for n in names]).T
lo=np.maximum(lo,model.jnt_range[1:,0]);hi=np.minimum(hi,model.jnt_range[1:,1]);ids=[model.geom(f'{side}_ankle_roll_sphere{i}').id for side in ['left','right'] for i in range(4)]
def fk(p,q,j):
 x=np.empty((len(p),8,3))
 for i,row in enumerate(np.c_[p,q,j]):
  d.qpos[:]=row;mj.mj_kinematics(model,d)
  for k,b in enumerate(bodies):x[i,k*4:k*4+4]=d.xpos[b]+offset[k]@d.xmat[b].reshape(3,3).T
 x[:,:,2]-=.002
 return x.reshape(-1,2,4,3)
bodies=model.geom_bodyid[ids][::4];offset=model.geom_pos[ids].reshape(2,4,3)
norm=lambda a:np.linalg.norm(a,axis=-1)
from scipy.ndimage import gaussian_filter1d as smooth
def repair(p,q,j):
 j=np.clip(smooth(j,1.8,axis=0,mode='nearest'),lo+.009,hi-.009)
 for side in ['left','right']:
  a,b=[names.index(side+'_ankle_'+k+'_joint') for k in ['pitch','roll']]
  r=.68*abs(j[:,b]);j[:,a]=np.clip(j[:,a],-.505+r,.545-r)
 x=fk(p,q,j);p=p.copy();h=x[...,2].min(2)
 speed=norm(np.gradient(x[...,:2],axis=0)*50).min(2)
 lift=np.maximum(.002-h.min(1),(.017*np.clip((speed-.65)/1.2,0,1)-h).max(1))
 p[:,2]+=np.clip(np.maximum(smooth(lift,1),lift),0,.035)
 return p,q,j
def stats(p,q,j,x):
 z=x[...,2];h=z.min(2);c=h<.025;v=np.diff(p,axis=0)*50;speed=norm(v[:,:2]);rot=R.from_quat(q[:,[1,2,3,0]])
 a=(h>.03).all(1);air=a[:-1]&a[1:];mask=(z[1:]<.01)&(z[:-1]<.01);slip=norm(np.diff(x[...,:2],axis=0))*50
 slip=np.where(mask,slip,np.inf).min(2);slip=slip[np.isfinite(slip)]
 return dict(speed=np.percentile(speed,[10,50,90]).tolist(),forward=np.median(rot[:-1].inv().apply(v)[:,0]),step=norm(v).max()/50,turn=(rot[:-1].inv()*rot[1:]).magnitude().max(),acc=norm(np.diff(v,axis=0)).max()*50,contact=c.mean(0).tolist(),strikes=(c[1:]&~c[:-1]).sum(0).tolist(),flight=(a & (np.r_[air,False]|np.r_[False,air])).mean(),floor=z.min(),slip=np.percentile(slip,[50,90,99]).tolist() if len(slip) else [99]*3,limit=np.minimum(j-lo,hi-j).min(),diamond=u.diamond_margins(j,names)[1].min(),velocity=(abs(np.diff(j,axis=0))*50/vmax).max())
def read(path):
 p,q,j,n,f=u.decode_motion(path);assert f==50 and abs(norm(q)-1).max()<1e-4
 return p,q,j[:,[n.index(i) for i in names]]
rows=[];pool=[]
for r in s+[dict(path='work/d2/ref6/charleston.npz',category='charleston',status='target',aliases=['charleston'],source_group='charleston')]:
 path=root/r['path'];cat=r['category'];dance=cat=='charleston'
 if dance:path=P(r['path']);assert u.sha256(path)=='55e01e0b133c2931d2bd55b211b80d85145d826b6dda83ea6ec64d7868b94ca7'
 else:assert tree[r['path']]==r['expected_git_blob']
 row={k:r.get(k) for k in ('path','status','category','aliases','source_group','sha256','native_frames','native_fps','release_delta')};rows.append(row)
 if not path.exists():
  assert r['upstream_group'] in ('slowly_walk_v0','run_plus_v0.2')
  row['same_bytes_as']=next((i['path'] for i in s if i['upstream_group']=='run_plus_v0.1' and i['sha256']==r['sha256']),None)
  row['decision']='alias' if row['same_bytes_as'] else 'not_local';continue
 if not dance:
  assert u.sha256(path)==r['sha256'] and u.blob_id(path)==r['expected_git_blob']
  raw_p,raw_q,raw_j,raw_names,hz=u.decode_motion(path)
  assert len(raw_p)==r['native_frames'] and hz==r['native_fps']
  row['order_to_mjcf']=[raw_names.index(n) for n in names]
  row['qnorm_error']=float(abs(norm(raw_q)-1).max())
 if not dance and not (r['family']=='F1_high' and r['aliases'] and not r['reserved_by'] and (r['status']=='accepted' or 's2l_' in path.name or 'CMU_106_03' in path.name or 'run_fast' in path.name)):
  row['decision']='outside_shortlist';continue
 if cat=='exclude':cat=row['category']='run'
 p,q,j=read(path);x=fk(p,q,j);row['raw']=stats(p,q,j,x);row['decision']='no_selected_window';row['windows']=[];row['sha256']=u.sha256(path);row['native_frames']=len(p);row['native_fps']=50
 if dance:assert len(p)==1016
 else:
  old=j;p,q,j=repair(p,q,j);x=fk(p,q,j);row['delta']=abs(j-old).max()
 for start in ([0] if dance else range(0,len(p)-124,25 if cat=='run' else 75)):
  end=len(p) if dance else min(len(p),start+(150 if cat=='run' else 225));sl=slice(start,end);m=stats(p[sl],q[sl],j[sl],x[sl]);m['delta']=0 if dance else abs(j[sl]-old[sl]).max();w=dict(start=start,end=end,metrics=m);row['windows'].append(w);pool.append((row,w,path))
 if '--probe' in sys.argv:
  m=row['raw'];print(path.stem[:36],len(p),*(round(float(i),3) for i in [m['speed'][1],m['forward'],m['flight'],m['floor'],m['slip'][1],m['limit'],m['diamond'],m['velocity'],m['acc']]))
def reject(m,cat):
 run=cat=='run';dance=cat=='charleston'
 gates={'speed/label':dance or (1.55<m['forward']<3.2 if run else .30<m['forward']<1.45),
 'flight':dance or (.035<=m['flight']<.36 if run else m['flight']<=.01),
 'steps':min(m['strikes'])>=2 and min(m['contact'])>.18,
 'slip':m['slip'][1]<(.60 if run else .32) and m['slip'][2]<1.3,
 'root':m['step']<.075 and m['turn']<.14 and m['acc']<36,
 'floor':m['floor']>-.006,'joints':m['velocity']<1 and m['limit']>.008 and m['diamond']>.0008,
 'edit':m['delta']<.14}
 return [k for k,v in gates.items() if not v]
chosen=[];seen=set();groups={'train':set(),'val':set()}
import ast,shutil
src=P('work/d2/pm/src/partymimic/f1/f1_constants.py');nodes=ast.parse(src.read_text()).body
assert names==ast.literal_eval(next(n.value for n in nodes if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='F1_JOINT_NAMES'))
fn=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name=='load_motion_npz');exec('from __future__ import annotations\n'+ast.unparse(fn))
for row,w,path in sorted(pool,key=lambda t:t[1]['metrics']['slip'][1]):
 m=w['metrics'];cat=row['category'];dance=cat=='charleston';aliases=set(row['aliases']);group=row['source_group'];split='val' if aliases & {'lafan1:subject5','cmu:subject84'} else 'train'
 w['reject']=reject(m,cat)
 if w['reject']:continue
 if group in seen or (cat=='walk' and 'cmu_slow_top25' not in path.name):w['reject']=['group_or_scope'];continue
 seen.add(group);groups[split].update(aliases|{group});row['decision']=split
 a,b=w['start'],w['end'];dest=out/split/(cat+'_'+group+'.npz');dest.parent.mkdir(exist_ok=True)
 orig=read(path);sl=slice(a,b)
 if dance:shutil.copyfile(path,dest)
 else:
  p,q,j=repair(*orig);u.write_motion(dest,p[sl],q[sl],j[sl],names,50,str(path))
 p,q,j=read(dest);loaded=load_motion_npz(str(dest));assert all(np.allclose(i,k) for i,k in zip(loaded,(p,q,j,50)))
 final=stats(p,q,j,fk(p,q,j));final['delta']=abs(j-orig[2][sl]).max();assert not reject(final,cat)
 raw=[v[sl] for v in orig];w['keep']=str(dest);chosen.append(dict(file=str(dest),sha256=u.sha256(dest),split=split,group=group,aliases=sorted(aliases),category=cat,source=str(path),source_sha256=u.sha256(path),interval=[a,b],frames=b-a,raw=stats(*raw,fk(*raw)),post=final,z_edit=abs(p[:,2]-raw[0][:,2]).max()))
 print(dest,a,b,np.round([final['forward'],final['flight'],*final['slip']],3))
assert not groups['train']&groups['val']
for split in groups:assert set((out/split).glob('*.npz'))=={P(i['file']) for i in chosen if i['split']==split}
versions={}
for lib in ['f1_all_e6b','f1_all_roll']:
 clips=[]
 for path in sorted((P('data/motions')/lib).glob('*.npz')):
  p,q,j=read(path);clips.append(dict(name=path.name,frames=len(p),sha256=u.sha256(path),metrics=stats(p,q,j,fk(p,q,j))))
 versions[lib]=dict(count=len(clips),diamond_negative=sum(c['metrics']['diamond']<-.0001 for c in clips),ordinary_negative=sum(c['metrics']['limit']<-.0001 for c in clips),velocity_over=sum(c['metrics']['velocity']>1 for c in clips))
 (out/(lib+'.json')).write_text(json.dumps(clips,allow_nan=False)+'\n')
alt=P('work/d2/final/charleston.npz');p,q,j=read(alt);versions['m16']=dict(sha256=u.sha256(alt),frames=len(p),metrics=stats(p,q,j,fk(p,q,j)),decision='same-source deployment only')
for version in ['prepared','full-audit']:
 t=load(version+'-manifest')['train'];versions[version]=dict(count=collections.Counter(i['category'] for i in t),frames=load(version+'-manifest')['train_frames_by_category'],source=collections.Counter(i['source'].split('/')[1] for i in t if '/' in i['source']))
diff=(base/'umr-diff.tsv').read_text().splitlines();added={i.split('\t')[1][9:] for i in diff if i.startswith('A') and i.endswith('.npz')};assert len(added)==200
new=[r for r in s if r['path'] in added];assert len(new)==200
versions['update']=dict(diff=collections.Counter(i[0] for i in diff),status=collections.Counter(r['upstream_group']+':'+r['status'] for r in new),identical_bytes=sum(r['sha256'] in {v['sha256'] for v in s if v['upstream_group']=='run_plus_v0.1'} for r in new))
for name,data in [('audit',rows),('manifest',dict(versions=versions,joints=names,clips=chosen,tools={str(p):u.sha256(p) for p in [P(__file__).relative_to(P.cwd()),src,P('tools/f1_unified_data.py'),P('assets/f1/f1_party.xml'),P('assets/f1/f1_urdf_limits.json')]}))]:
 (out/(name+'.json')).write_text(json.dumps(data,default=lambda x:x.item(),ensure_ascii=False,indent=2 if name=='manifest' else None,allow_nan=False)+'\n')
print(versions);assert all(sum(c['split']==sp and c['category']==cat for c in chosen)>=k for sp,k in [('train',2),('val',1)] for cat in ['walk','run']) and any(c['category']=='charleston' for c in chosen)
