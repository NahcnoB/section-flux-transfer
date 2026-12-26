"""Secondary 1h check. Divide by the sum of wet bilinear weights instead of using the zero extension."""
from pathlib import Path
import os,sys
import numpy as np, pandas as pd
from wall_trace import Trace

def run(source,out):
    source=Path(source).resolve()
    out=Path(out).resolve()
    sys.path.insert(0,str(source))
    cwd=Path.cwd()
    try:
        os.chdir(out)
        from analysis import Grid,h
        from budget import groups,cliprule
    finally: os.chdir(cwd)
    rows=[]
    with np.load(source/'data/means.npz',allow_pickle=False) as f:
        for r,b in pd.read_csv(source/'data/design.csv').groupby('r'):
            s=Grid(r);gp=groups(s)
            tr=Trace(r,1,256,s.W,h)
            nw=s.W.sum()
            weight=tr.op[:,:nw]@np.ones(nw)*tr.tx + tr.op[:,nw:]@np.ones(nw)*tr.ty
            assert abs(1-weight.min()-tr.dry)<1e-12 and weight.min()>.9
            for rec in b.itertuples(index=False):
                site=rec.region.split('_')[0]
                i=rec.i;j=int(site=='rear')
                err,dns=np.split(f['a%d'%i][j],2)
                d=s.apply(f['d%d'%i][j])
                sq=d['SQ'];d['clip004']=np.stack([cliprule(sq[0],gp,.004),sq[1]])
                v=tr.apply(np.stack([z-err for z in d.values()]))
                rows.append(pd.DataFrame(dict(i=i,site=site,r=r,group='primary' if i<210 else 'transfer',
                              method=list(d),zero=np.sqrt((v*v).mean(1)),
                              wet=np.sqrt(((v/weight)**2).mean(1)))))
    t=pd.concat(rows)
    t.to_csv(out/'wall_wet.csv',index=False)
    key=['group','site','i','r']
    z=t.pivot(index=key,columns='method',values='zero');w=t.pivot(index=key,columns='method',values='wet')
    for lab in ['SQ','clip004']:
        a=z[lab]+1.e-10<z.FQ;b=w[lab]+1.e-10<w.FQ
        print(lab,'<FQ wins at 1h with dry=0 and wet renormalization')
        print(pd.DataFrame(dict(zero=a,wet=b,flip=a!=b)).groupby(level=['group','site']).sum())
    print('Largest absolute RMS change',abs(t.zero-t.wet).max())

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,default=Path('wall_results'))
    cfg=p.parse_args()
    run(cfg.source,cfg.out)
