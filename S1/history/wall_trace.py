"""Offset tangential velocity from S1 mean fields. No DNS, model or time series access."""
from pathlib import Path
import sys, os
import numpy as np
import pandas as pd
from scipy import sparse

def contour(r,d,n):
    """Midpoints along four equal offset arcs. Orient all tangents from front to back."""
    c=0.5-r
    radius=r+d
    L=2*c+np.pi*radius/2
    a=(np.arange(n)+.5)*L/n
    theta=np.clip((a-c)/radius,0,np.pi/2)
    X=np.where(a<c,a,c+radius*np.sin(theta))
    Y=np.where(a>L-c,L-a,c+radius*np.cos(theta))
    tx=np.cos(theta)
    ty=-np.sin(theta)
    # Orientation at each point is locally downstream even on the incident half.
    # Vertical straight runs have tx=0 and ty=+/-1.
    tx[a>=L-c]=0.
    ty[a<=c]=0.
    ans=[]
    for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        ans.append(np.vstack((sx*X,sy*Y,tx,sy*sx*ty)))
    return np.hstack(ans),4*L

class Trace:
    def __init__(self,r,level,n,W,h):
        self.n=n
        self.level=level
        self.h=h
        (x,y,tx,ty),self.length=contour(r,level*h,n)
        self.x=x;self.y=y;self.tx=tx;self.ty=ty
        assert np.max(abs(tx*tx+ty*ty-1))<1e-13
        assert np.all(x[:2*n]>0) and np.all(x[2*n:]<0)
        c=.5-r
        assert np.max(abs(np.hypot(np.maximum(abs(x)-c,0),np.maximum(abs(y)-c,0))-r-level*h))<1e-13
        j,k=x/h+31.5,y/h+31.5
        X,Y=np.floor(j).astype(int),np.floor(k).astype(int)
        assert X.min()>=0 and Y.min()>=0 and X.max()<63 and Y.max()<63
        xw,yw=j-X,k-Y
        row=np.arange(4*n)
        op=sparse.csr_matrix((4*n,W.size))
        for a,b in [(0,0),(0,1),(1,0),(1,1)]:
            w=(xw if a else 1-xw)*(yw if b else 1-yw)
            op+=sparse.csr_matrix((w,(row,(Y+b)*64+X+a)),shape=op.shape)
        xx,yy=np.meshgrid((np.arange(64)-31.5)*h,(np.arange(64)-31.5)*h)
        for f,ref in [(xx,x),(yy,y),(xx*yy,x*y),(xx*0+1,x*0+1)]:
            assert np.max(abs(op@f.ravel()-ref))<1e-13
        wet=op[:,W.ravel()]
        miss=op[:,~W.ravel()]@np.ones((~W).sum())
        self.dry=float(np.max(miss))
        self.affected=float(np.mean(miss>1e-12))
        if level>=2:assert self.dry==0
        self.op=sparse.hstack((wet.multiply(tx[:,None]),wet.multiply(ty[:,None])),format='csr')
        assert np.max(abs(self.op@np.r_[np.ones(W.sum()),np.zeros(W.sum())]-tx*(1-miss)))<1e-13
        assert np.max(abs(self.op@np.r_[np.zeros(W.sum()),np.ones(W.sum())]-ty*(1-miss)))<1e-13

    def apply(self,fields):
        return (self.op@fields.reshape(len(fields),-1).T).T

    def scores(self,fields):
        """Fields[0] is always the reference. Return one row for each estimate."""
        vals=self.apply(fields); dns=vals[0]
        norm=np.sqrt(np.mean(dns**2))
        assert norm>1.e-10
        rms=np.sqrt(np.mean((vals[1:]-dns)**2,axis=1))
        down=vals[:,:2*self.n]
        rev=down<0
        strong=abs(down[0])>=.01
        miss=rev[1:]!=rev[0]
        f=rev.mean(axis=1)
        b=rev.reshape(len(vals),2,self.n)
        single=(~b[:,:,0]) & b[:,:,-1] & (np.sum(b[:,:,1:]!=b[:,:,:-1],axis=2)==1)
        return dict(trace_rms=rms, dns_rms=norm, rel_pct=100*rms/norm,
                    sign_diff=miss.mean(axis=1), dns_reverse=f[0], reverse=f[1:],
                    reverse_error=abs(f[1:]-f[0]), strong_frac=float(strong.mean()),
                    strong_diff=miss[:,strong].mean(axis=1) if strong.any() else np.nan,
                    dns_single=int(single[0].sum()), single=single[1:].sum(axis=1),
                    paired_single=(single[1:]&single[0]).sum(axis=1))

def run(source,out):
    # S1 analysis.py creates result/ on import. Isolate the side effect in the output directory.
    source=Path(source).resolve();out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(source))
    cwd=Path.cwd()
    try:
        os.chdir(out)
        from analysis import Grid,h
        from budget import groups,cliprule
    finally:os.chdir(cwd)
    design=pd.read_csv(source/'data/design.csv',float_precision='round_trip')
    rows=[];geom=[]
    with np.load(source/'data/means.npz',allow_pickle=False) as archive:
        for r,sub in design.groupby('r'):
            grid=Grid(r);gp=groups(grid)
            sample={(level,n):Trace(r,level,n,grid.W,h) for level in (1,2,3) for n in (256,512)}
            for (level,n),u in sample.items():
                geom.append(dict(r=r,offset=level,n=n,length=u.length,dry_weight_max=u.dry,dry_fraction=u.affected))
            for rec in sub.itertuples(index=False):
                i=rec.i;side=int(rec.region=='rear_corner')
                assert rec.region in ('front_corner','rear_corner')
                b,dns=np.split(archive['a%d'%i][side],2,axis=0)
                inc=grid.apply(archive['d%d'%i][side])
                sq=inc['SQ'];u=cliprule(sq[0],gp,.004)
                assert abs(grid.obs['Q']@u).max()<1e-11 and abs(grid.obs['F']@u).max()<.004+1e-11
                inc['clip004']=np.vstack((u,sq[1]))
                names=list(inc)
                fields=np.stack([dns]+[dns-b+d for d in inc.values()])
                tag=dict(i=i,r=r,g=rec.S,Re=rec.Re,site=('front','rear')[side],
                         group='primary' if i<210 else 'transfer')
                for (level,n),trace in sample.items():
                    rows.append(pd.DataFrame(dict(**tag,offset=level,n=n,method=names,**trace.scores(fields))))
    df=pd.concat(rows,ignore_index=True)
    assert len(df)==280*8*6
    assert np.isfinite(df.trace_rms).all()
    assert (df[df.group=='primary'].r>=.25).all() and (df[df.group=='transfer'].r==.1875).all()
    df.to_csv(out/'wall_cases.csv',index=False)
    pd.DataFrame(geom).to_csv(out/'wall_geometry.csv',index=False)
    group=['group','site','offset','method']
    scores=['trace_rms','rel_pct','sign_diff','strong_diff','reverse_error','reverse','dns_reverse','strong_frac']
    m=df[df.n==256].copy()
    summary=m.groupby(group)[scores].median()
    summary['count']=m.groupby(group).size()
    summary[['dns_single','single','paired_single']]=m.groupby(group)[['dns_single','single','paired_single']].sum()
    summary.to_csv(out/'wall_summary.csv')
    pairs=[]
    for (cohort,site,k,n),s in df.groupby(['group','site','offset','n']):
        for key in scores[:5]:
            table=s.pivot(index='i',columns='method',values=key)
            for ref in ['B','SQ','FQ','base']:
                for name in table.columns:
                    if name==ref:continue
                    diff=(table[name]-table[ref]).dropna()
                    pairs.append(dict(group=cohort,site=site,offset=k,n=n,method=name,ref=ref,metric=key,
                                 count=len(diff),wins=int((diff< -1.e-10).sum()),ties=int((abs(diff)<=1.e-10).sum()),
                                 losses=int((diff>1.e-10).sum()),median_difference=diff.median()))
    pairs=pd.DataFrame(pairs)
    pairs.to_csv(out/'wall_pairs.csv',index=False)
    keys=['i','site','method','offset']
    a=df[df.n==256].set_index(keys);b=df[df.n==512].set_index(keys)
    print('Maximum change on doubling',abs(a[scores[:5]]-b[scores[:5]]).max().to_dict())
    print(summary.reset_index().query('offset==2').round(6).to_string(index=False))
    print(pairs[(pairs.n==256)&(pairs.method=='SQ')&(pairs.ref=='FQ')].round(6).to_string(index=False))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,default=Path('wall_results'))
    cfg=p.parse_args()
    run(cfg.source,cfg.out)
