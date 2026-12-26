"""Response grid for CV_PLAN.md. Run from S1. No model fitting or new flow solves."""
import os
for k in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.ndimage import map_coordinates
from analysis import Grid,h,sdf
from transport import Mesh
from budget import groups,cliprule
from pathlib import Path
limits=(0.,.00025,.0005,.001,.002,.004,.008,.016,.032,.064)
variants=('main','low','high','up','split','redraw')
def compare(x,y):
    return 100*np.linalg.norm(x-y)/np.linalg.norm(y)
def onejob(job):
    r,variant,chunk,njobs=job
    d=pd.read_csv('data/design.csv',float_precision='round_trip')
    frame=d.loc[d.r==r]
    frame=frame.iloc[chunk::njobs]
    a=np.load('data/means.npz')
    s=Grid(r);block=groups(s)
    m=Mesh(s.W,h)
    g=m
    if variant=='split':g=Mesh(s.W.repeat(2,axis=0).repeat(2,axis=1),h/2,False)
    if variant=='redraw':
        y,x=np.indices((128,128))
        mask=sdf((x-63.5)*h/2,(y-63.5)*h/2,r)>0.
        g=Mesh(mask,h/2)
        coords=np.array([y[mask],x[mask]])*.5-.25
    def solve(z):
        if variant=='redraw':
            v=np.zeros((2,64,64));v[:,s.W]=z
            z=np.array([map_coordinates(vel,coords,order=1,mode='nearest') for vel in v])
            f,e,repair,outer=g.repair(z)
        else:
            f,e,repair,outer=m.repair(z)
            if variant=='split':f,e=m.split(f,e,g)
        w,leave,c,cl,res=g.solve(f,e,1./(t.Re*{'low':.5,'high':2.}.get(variant,1.)),scheme='up' if variant=='up' else 'fit')
        return w,leave,cl,res,repair,outer
    rows=[]
    for t in frame.itertuples(index=False):
        j=int(t.region.startswith('rear'))
        b,dns=np.split(a['a%d'%t.i][j],2,axis=0)
        v0=dns-b
        B=a['d%d'%t.i][j]
        inc=s.apply(B); sq=inc['SQ']; fq=inc['FQ']
        peak=abs(s.obs['F']@sq[0]).max()
        wt,lt,c0,r0,repair,outer=solve(dns)
        cache={}
        T=1 if t.r<.25 else 900
        for eps in limits:
            alpha=min(1.,eps/peak) if peak>0 else 1.
            d=sq.copy();d[0]=cliprule(sq[0],block,eps)
            ds={'clip':d}
            if variant=='main':ds.update(shrink=alpha*sq,blend=fq+alpha*(sq-fq))
            for method,u in ds.items():
                q=abs(s.obs['Q']@u[0]).max();fmax=abs(s.obs['F']@u[0]).max()
                assert q<1.e-11 and fmax<=eps+1.e-11
                if eps==0 and method=='clip':assert abs(fq-u).max()<1.e-11
                if eps==.064:assert abs(sq-u).max()<1.e-11
                if eps>=peak-1.e-14:
                    if 'sq' not in cache:cache['sq']=solve(v0+sq)
                    response=cache['sq']
                elif method=='blend' and eps==0:response=cache['fq']
                else:response=solve(v0+u)
                w,leave,cl,res,_,_=response
                if method=='clip' and eps==0:
                    cache['fq']=response;wf=w;mf=w.sum()
                x=u[:,s.c];mult=T*h*h
                score=np.sqrt(1.e4/t.N*(t.ss+mult*np.sum(x*(x-2*b[:,s.c]))))
                err=100*abs(w.sum()-wt.sum())/wt.sum()
                wall=compare(w,wt)
                rows.append(dict(i=t.i,r=r,g=t.S,Re=t.Re,site=t.region.split('_')[0],variant=variant,method=method,
                   eps=eps,alpha=alpha,peak=peak,Qmax=q,Fmax=fmax,corner=score,total=err,profile=wall,out=compare(leave,lt),
                   shift_M=100*abs(w.sum()-mf)/mf,shift_W=compare(w,wf),scale_M=mf/wt.sum(),
                   scale_W=np.linalg.norm(wf)/np.linalg.norm(wt),release=w.sum(),reference=wt.sum(),
                   dns_repair=repair,dns_edge=outer,closure=max(c0,cl),residual=max(r0,res)))
    print('completed',job,len(rows),flush=True)
    return pd.DataFrame(rows)
def run(which='all'):
    from multiprocessing import get_context
    jobs=[]
    for v in variants:
        if which!='all' and ((which=='main')!=(v=='main')):continue
        for r in [.1875,.25,.375,.5]:
            if v!='main' and r<.25:continue
            n=2 if v in ('main','redraw','split') else 1
            jobs.extend((r,v,i,n)for i in range(n))
    with get_context('spawn').Pool(min(4,int(os.environ.get('CV_WORKERS',4)))) as pool:
        out=pd.concat(pool.map(onejob,jobs,chunksize=1))
    out=out.sort_values(['i','site','variant','method','eps']).reset_index(drop=True)
    print(which,len(out),out[['residual','closure']].max().to_dict(),flush=True)
    out.to_csv('result/'+{'main':'fold_main','other':'fold_other','all':'cv_sweep'}[which]+'.csv',index=False)
if __name__=='__main__':
    import sys
    run(sys.argv[1]if len(sys.argv)>1 else 'all')
