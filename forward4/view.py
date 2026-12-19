import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'v3b')
import render as r
out=Path('forward4')/sys.argv[1];rows=json.loads((out/'results.json').read_text()) if (out/'results.json').exists() else {}
colors=['#ffbd68','#4ad6ef','#66efb2'];bg='#0c1828';white='#f1f5fa'
font={i:ImageFont.load_default(size=i) for i in range(14,43)}
def text(d,x,y,t,n=19,c=white):d.text((x,y),t,font=font[n],fill=c)
def speed(p,k=25):
    i=np.arange(len(p));j=np.maximum(0,i-k);return (p[i]-p[j])*50/np.maximum(1,i-j)
def plot(d,xy,values,low,high,cursor=None):
    x,y,w,h=xy;N=len(values[0]);dx=w/(N-1)
    for a in np.linspace(low,high,5):
        b=y+h*(high-a)/(high-low);d.line((x,b,x+w,b),'#2e435b');text(d,x-48,b-8,f'{a:.2f}',14)
    for u,c in zip(values,colors):
        points=[(x+i*dx,y+h*(high-v)/(high-low)) for i,v in enumerate(u) if np.isfinite(v)]
        if len(points)>1:d.line(points,c,2)
    if cursor is not None:d.line((x+cursor*dx,y,x+cursor*dx,y+h),white,2)
def series(z):
    cmd=z['log'][:,0];return [np.where(cmd>=0,cmd,np.nan),speed(z['ref_root_pos'][:,0]),speed(z['root_pos'][:,0])]
def graphs():
    im=Image.new('RGB',(1450,1640),bg);d=ImageDraw.Draw(im);text(d,55,24,'F1   /   FORWARD     +     SETTLE                                     CMD          REF          MEAS',28)
    for j,c in enumerate(colors):d.line((957+j*142,65,1045+j*142,65),c,4)
    for k,name in enumerate(['span','edge','s0.8_0','s1.5_0','dance']):
        z=np.load(out/(name+'.npz'));y=107+k*300;a=rows[name]['at'];p=z['root_pos'][:,:2];t=rows[name]['stop'];text(d,83,y,f'{name}    /    X speed (m/s)     0 - {(len(p)-1)/50:.2f} s');plot(d,(83,y+44,690,197),series(z),-.8,2,a)
        u=np.linalg.norm(np.stack([speed(q,10) for q in p.T]),axis=0)[a:];dist=np.linalg.norm(p[a:]-p[a],axis=1);text(d,885,y,'STOP  /  XY speed (green, m/s)   distance (blue, m)');plot(d,(885,y+44,505,197),[np.full(len(u),.08),dist,u],0,2,t['delay']*50);text(d,886,y+248,f"0 - 5.48 s    |    settled {t['delay']:.2f} s    |    {t['distance']:.3f} m",16)
    im.save(out/'curves.png')
    pts=[v['platform'][0] for k,v in rows.items() if k.startswith('v')];im=Image.new('RGB',(1040,710),bg);d=ImageDraw.Draw(im);text(d,65,22,'F1   /   Steady X speed (m/s)    vs    command (m/s)',26)
    for i in range(11):
        x=84+88*i;y=620-50*i;d.line((x,80,x,620),'#294058');d.line((84,y,964,y),'#294058');text(d,x-15,633,f'{.5+i/10:.1f}');text(d,34,y-8,f'{.5+i/10:.1f}')
    d.line((84,620,964,120),colors[0],2)
    for k,col in [('ref',colors[1]),('actual',colors[2])]:
        ps=[(84+880*(m['cmd']-.5),620-500*(m[k]-.5)) for m in pts];d.line(ps,col,2)
        for x,y in ps:d.ellipse((x-4,y-4,x+4,y+4),fill=col)
    text(d,84,669,'reference',18,colors[1]);text(d,250,669,'measured',18,colors[2]);text(d,530,669,'walk < 0.98   /   run >= 0.98');im.save(out/'speed.png')

def overlay(rgb,name,clip,k,fonts):
    i=clip.samples[k];im=Image.new('RGB',(1280,720),bg);im.paste(Image.fromarray(rgb));d=ImageDraw.Draw(im);v,p,w,amp,_=clip.log[i];mode='CHARLESTON' if v==-1 else 'FINISH' if v==-2 else 'BRIDGE' if v==-3 else 'STAND REF' if not amp else ('RUN' if w>=.5 else 'WALK')+(' / BRAKE' if v==0 else '')
    text(d,926,35,'F1    /    FORWARD  04',21,colors[1]);text(d,926,88,mode,33);text(d,926,147,f'{i/50:06.2f} s    /    {name}',20)
    for j,(label,u,col) in enumerate(zip(['CMD','REF X','MEAS X'],clip.series,colors)):
        text(d,926,220+56*j,label,22,col);text(d,1060,213+56*j,'--' if np.isnan(u[i]) else f'{u[i]:+.2f} m/s',29,col)
    text(d,926,409,'0.5 s trailing   /   full trace',17);plot(d,(967,458,287,148),clip.series,-.8,2,i);text(d,926,655,f'Ankle margin min   {clip.margin[i]:+.3f} rad',19)
    return im.tobytes()
if __name__=='__main__':
    if rows:graphs()
    r.overlay=overlay;model=r.load_vis(r.BASE.parent/'assets/f1/f1_party_vis.xml',896,720);model.vis.global_.fovy=45;model.vis.quality.offsamples=4
    with r.mj.Renderer(model,height=720,width=896) as ren:
        for name in sys.argv[2:]:
            z=np.load(out/(name+'.npz'));pose=z['qpos'];samples=range(0,len(pose),2);margin=np.minimum.accumulate(z['sub_ankle_margin'].min(1));clip=r.SimpleNamespace(pose=pose,samples=samples,series=series(z),log=z['log'],margin=np.r_[margin[0],margin[3::4]])
            print(name,r.encode(out/(name+'.mp4'),25,r.frames(ren,model,name,clip,None),len(samples)),flush=True)
