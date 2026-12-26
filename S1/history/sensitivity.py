"""Exploratory diagnostics added after the main internal test. See README."""
from pathlib import Path
import numpy as np,pandas as pd
def run(path=Path("result")):
    s=pd.read_csv(path/'cv_sweep.csv',float_precision='round_trip').query("r>=.25 and method=='clip'")
    ids=['i','site','r','Re','g']
    rows=[]
    for k in ['total','profile']:
        y=s.pivot(index=ids,columns=['variant','eps'],values=k)
        d={v:y[v][.064]-y[v][0.] for v in ['main','up','split','low','high','redraw']}
        for label,modes in [('numerics',['up','split']),('diffusivity',['low','high']),('geometry',['redraw'])]:
            band=np.maximum.reduce([abs(d[v]-d['main']) for v in modes])
            raw=np.maximum.reduce([abs(y[v][e]-y['main'][e]) for v in modes for e in [0.,.064]])
            f=d['main'].rename('gain').reset_index()
            f=f.assign(output=k,test=label,change=band,error_change=raw,
                     stable=(np.minimum.reduce([d[q]for q in ['main']+modes])>1e-8).astype(int),
                     exceeds=(f.gain>band+1e-8).astype(int),exceeds_raw=(f.gain>raw+1e-8).astype(int))
            rows.append(f)
    z=pd.concat(rows);z.to_csv('result/sensitivity.csv',index=False)
    print(z.groupby(['output','test'])[['stable','exceeds','exceeds_raw']].sum())
    print(z.groupby(['output','test'])[['gain','change','error_change']].median())
    d=s.query("variant=='main' and eps==0")
    print('DNS repair',d.groupby('site').dns_repair.agg(['median','min','max']))
    b=pd.read_csv('data/blocks.csv')
    b['delta']=b.FQ-b.SQ
    z=b.groupby(['region','r','first','last']).agg(q10=('delta',lambda v:v.quantile(.1)),q50=('delta','median'),q90=('delta',lambda v:v.quantile(.9)),n=('delta','size')).reset_index()
    assert len(z)==18 and z.n.eq(35).all()
    z.to_csv('result/block_summary.csv',index=False)
    print(z.groupby(['region','r']).q50.agg(['min','max']))
    # Optional output-limited replacement tested jointly on three discretizations.
    f=s.query("variant in ['main','up','split'] and eps<=.004")
    t=f.groupby(ids+['eps'])[['shift_M','shift_W']].max().reset_index()
    eligible=t[(t.shift_M<=.5)&(t.shift_W<=.5)]
    sel=eligible.groupby(ids).eps.max().reset_index()
    assert len(sel)==210
    chosen=s.merge(sel,on=ids+['eps'],validate='m:1')
    cols=['corner','total','profile']
    fq=s[s.eps==0][ids+['variant']+cols]
    out=chosen.merge(fq,on=ids+['variant'],suffixes=('','_FQ'),validate='1:1')
    for k in cols:out['d_'+k]=out[k]-out[k+'_FQ']
    out['ok']=((out.shift_M<=.5)&(out.shift_W<=.5)).astype(int)
    out['all_lower']=(out[['d_'+k for k in cols]]< -1e-8).all(axis=1).astype(int)
    out.to_csv('result/joint.csv',index=False)
    print(out.groupby('variant')[['ok','all_lower']].sum(),out.groupby('variant')[['d_corner','d_total','d_profile']].median())
    print('strictly better corner',(out.d_corner< -1e-8).sum()/6)
if __name__=='__main__':run()
