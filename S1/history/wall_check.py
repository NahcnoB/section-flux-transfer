"""Independent interpolation and geometry checks for the offset velocity statistic."""
from pathlib import Path
import os,sys
import numpy as np,pandas as pd
from scipy.ndimage import map_coordinates
from wall_trace import Trace

def verify(source,out):
    source=Path(source).resolve();out=Path(out).resolve()
    sys.path.insert(0,str(source))
    cwd=Path.cwd()
    try:
        os.chdir(out)
        from analysis import Grid,h
        from budget import groups,cliprule
    finally:os.chdir(cwd)
    z=pd.read_csv(out/'wall_cases.csv',float_precision='round_trip')
    assert len(z)==280*8*6
    assert z.notna().all(axis=None)
    assert z.strong_frac.min()>0
    ref=z.set_index(['i','site','offset','n','method'])
    checks=0;worst=0.;gap=0.;devunit=0.;worst2=0.
    rng=np.random.default_rng(351)
    with np.load(source/'data/means.npz',allow_pickle=False) as f:
      for r,block in pd.read_csv(source/'data/design.csv').groupby('r'):
        s=Grid(r);gp=groups(s)
        ids=np.arange(64)
        GX,GY=np.meshgrid((ids-31.5)*h,(ids-31.5)*h)
        c=.5-r
        assert np.array_equal(s.W,np.hypot(GX-np.clip(GX,-c,c),GY-np.clip(GY,-c,c))>r)
        for k in [1,2,3]:
          for n in [256,512]:
            u=Trace(r,k,n,s.W,h)
            x,y=u.x,u.y
            nx=(x-np.clip(x,-c,c))/(r+k*h)
            ny=(y-np.clip(y,-c,c))/(r+k*h)
            tangent=np.stack([ny,-nx])*np.sign(y)[None,:]
            assert abs(tangent[0]-u.tx).max()<1e-12 and abs(tangent[1]-u.ty).max()<1e-12
            speed=np.hypot(np.diff(x[:n]),np.diff(y[:n]))
            ds=u.length/(4*n)
            assert np.max(speed)<=ds+2e-14
            assert np.min(speed)>=ds*(1-ds*ds/(20*(r+k*h)**2))-1e-14
            # Reference interpolation of DNS and errors as separate scalar arrays.
            q=np.stack([y/h+31.5,x/h+31.5])
            def trace(v):
                a=np.zeros((2,64,64));a[:,s.W]=v
                return (np.stack([map_coordinates(ai,q,order=1,prefilter=False) for ai in a])*tangent).sum(axis=0)
            pr=rng.standard_normal((2,s.W.sum()))
            gap=max(gap,abs(trace(pr)-u.apply(pr[None])[0]).max())
            for rec in block.itertuples(index=False):
                site=rec.region.split('_')[0];j=int(site=='rear')
                b,dns=np.split(f['a%d'%rec.i][j],2,axis=0)
                v=s.apply(f['d%d'%rec.i][j])
                sq=v['SQ'];v['clip004']=np.stack([cliprule(sq[0],gp,.004),sq[1]])
                for name,val in v.items():
                    obs=trace(val-b)
                    err=abs(np.linalg.norm(obs)/np.sqrt(len(obs))-ref.at[(rec.i,site,k,n,name),'trace_rms'])
                    worst=max(err,worst);checks+=1
                    if k==2:worst2=max(worst2,err)
    assert worst<1e-12 and gap<1e-12
    print('Independent reconstruction of tangents from normals and piecewise bilinear sampling using scipy.ndimage.map_coordinates')
    print('Max pointwise difference for random fields',gap)
    print('RMS cases checked',checks,'max difference',worst,'max at 2h',worst2)
    print('By comparison with the 512-point-per-quadrant trace')
    t=z.pivot(index=['i','group','site','offset','r','method'],columns='n',values='trace_rms')
    print('Absolute error change by offset',(t[256]-t[512]).abs().groupby(level='offset').max().to_dict())
    p=pd.read_csv(out/'wall_pairs.csv')
    keys=['group','site','offset','metric','method','ref']
    for m in ['SQ','clip004']:
        u=p[(p.method==m)&(p.ref=='FQ')&(p.metric=='trace_rms')].pivot(index=keys,columns='n',values='wins')
        assert np.array_equal(u[256],u[512])
        print(m,'vs FQ win counts identical under quadrature doubling')
    for n in [256,512]:
        z0=z[z.n==n].pivot(index=['group','i','r','site','offset'],columns='method',values='trace_rms').reset_index()
        for m in ['SQ','clip004']:
            print(m,'vs FQ wins with n =',n)
            print(z0.assign(win=(z0[m]+1.e-10<z0['FQ']).astype(int)).pivot_table(index=['site','r'],columns='offset',values='win',aggfunc='sum').to_string())
    print('PASS')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,default=Path('wall_results'))
    cfg=p.parse_args()
    verify(cfg.source,cfg.out)
