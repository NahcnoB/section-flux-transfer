"""Reduce the case tables, cross-check direct sums and print manuscript statistics."""
import numpy as np,pandas as pd,json,sys
from pathlib import Path
read=lambda p:pd.read_csv(p,float_precision='round_trip')
x=read('result/cases.csv');o=read('result/flux.csv')
budget=read('result/relaxation.csv')
m=x[x.r>=.25].copy();q=x[x.r<.25]
assert len(x)==280 and len(m)==210 and len(q)==70 and x[['i','site']].drop_duplicates().shape[0]==280
assert x.groupby(['r','site']).size().eq(35).all()
for name in ['direct','classified']:
    b=read('data/'+name+'.csv');b['site']=b.region.str.split('_').str[0]
    b=b.rename(columns={'mean_floor':'mean','instant_floor':'step','instant':'step','P2':'base'})
    A=m.set_index(['i','site']).sort_index()
    B=b.set_index(['i','site']).sort_index()
    assert B.index.equals(A.index)
    for k in ['SQ','FQ','mean','step','static','base','B']:
        if k in B:
            assert np.max(abs(A[k]-B[k]))<1e-9
a=read('data/blocks.csv')
assert len(a)==630 and (a.SQ<a.FQ).all()
summary={}
for site in ['front','rear']:
    for r,key in [(0,'all'),(.25,'q'),(.375,'m'),(.5,'c'),(.1875,'new')]:
        y=x[(x.site==site)&((x.r==r)if r else(x.r>=.25))]
        s={k:float(y[k].median())for k in ['base','B','SQ','FQ','AQ','mean','static','fluct','Amin','UQ','TQ']}
        if r!=.1875:
            s.update({k:float(y[k].median())for k in ['step','threshold']})
        s['n']=len(y)
        for k in ['FQ','AQ','mean','static','Amin','UQ','step']:
            if r==.1875 and k=='step':continue
            s['SQ_below_'+k]=int((y.SQ+1.e-8<y[k]).sum())
        s['static_share']=float(np.median((y.static**2-y.SQ**2)/(y.FQ**2-y.SQ**2)))
        s['min_margin']=float((y['mean']-y.SQ).min())
        summary[site+'_'+key]=s
    y=m[m.site==site].set_index('i').sort_index()
    h=budget[(budget.site==site)&(budget.r>=.25)&(budget.eps==.004)].set_index('i').sort_index()
    assert y.index.equals(h.index)
    print(site,'tolerance 0.004', [(k,(h[k]<y.SQ-1e-8).sum())for k in ['L','H','error']])
    s=summary[site+'_all']
    for k in ['L','H','error']:s['below_'+k]=int((h[k]<y.SQ-1e-8).sum())
    s['clipped']=float(h.error.median())
    s['clipped_A']=float(h.A.median())
    s['min_eps']=float(y.threshold.min());s['max_eps']=float(y.threshold.max())
    s['wins_FQ']=int((h.error<y.FQ-1e-8).sum())
    for name in ['base','B','SQ','FQ','AQ','UQ','TQ']:
        p=o[(o.site==site)&(o.r>=.25)&(o.method==name)]
        for k in ['Q','F','A','I','U','div']:
            s[name+'_'+k]=float(p[k].median()*(1 if k=='div' else 1000))
    c=a[a.region==site+'_corner']
    s['block_counts']=[int((d.SQ<d.instant).sum())for _,d in c.groupby('first')]
    print(site,s)
for name in ['ellipse','ellipse_aq']:
    p=read('analytic/'+name+'.csv')
    assert len(p)==160
    p=p[(p.parity=='even')&(p.m==32)]
    summary[name]={k:float(p[k].median()) for k in p if k.endswith(('_pct','_max_flux'))}
summary['grid']={'m':int(p.m.iloc[0]),'pitch':1/32}
Path('result/statistics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print('PASS. Projection statistics and independent records agree for all primary sites.')

