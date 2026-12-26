"""Retrospective ceiling comparisons. Run after transport.py and stress.py."""
import numpy as np
import pandas as pd
from pathlib import Path
def run():
    root=Path('result')
    t=pd.read_csv(root/'transport.csv',float_precision='round_trip').query('r>=.25')
    s=pd.read_csv(root/'stress.csv',float_precision='round_trip').query("mult==1 and method=='matched'")
    ids=['i','site','r','Re','g']
    keys=ids+['Sc','split','scheme']
    wall=t.pivot(index=keys,columns='method',values='profile')
    v=t.pivot(index=keys,columns='method',values='corner')
    eps=1e-8
    assert (v.C4<v.FQ-eps).all()
    z=wall[['SQ','C4','FQ']].copy()
    z['corner_gain']=v.FQ-v.C4
    z['lower']=np.maximum(z.C4,z.FQ)
    z['upper']=z.SQ
    z['width']=(z.upper-z.lower).clip(lower=0)
    z['overlap']=(z.width>eps).astype(int)
    z['at_FQ']=((z.C4<z.FQ-eps)&(z.SQ>z.FQ+eps)).astype(int)
    n=z.groupby(ids).at_FQ.transform('sum')
    z['variants']=n
    z=z.reset_index()
    main=(z.Sc==1)&(z.split==1)&(z.scheme=='fit')
    z=z.merge(s[ids+['profile']].rename(columns={'profile':'scaled'}),on=ids,how='left',validate='m:1',sort=False)
    z.loc[~main,'scaled']=np.nan
    z['also_scaled']=np.where(main,((z.at_FQ==1)&(z.scaled>z.FQ+eps)).astype(int),np.nan)
    b=z.loc[main]
    assert len(z)==1050 and len(b)==len(s)==210 and b.scaled.notna().all()
    print('Feasible interval',b.overlap.sum(),'median positive width',b.loc[b.overlap==1,'width'].median())
    print('At FQ',b.at_FQ.sum(),'also scaled',int(b.also_scaled.sum()),'all five',(b.variants==5).sum())
    print(z.groupby(['Sc','split','scheme']).at_FQ.sum())
    z.to_csv(root/'decision.csv',index=False)
if __name__=='__main__':run()
