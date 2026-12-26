"""Postprocessing calibration and output contracts. See CV_PLAN.md. Run from S1."""
from pathlib import Path
import numpy as np,pandas as pd
tol=1e-8
ids=['i','site','r','g','Re']
train_r=[.25,.375,.5]
scores=['corner','total','profile','out']
guards=['total','profile']
read=lambda name: pd.read_csv('result/'+name+'.csv',float_precision='round_trip')
def augment(d):
    fq=d[(d.method=='clip')&(d.eps==0)][ids+['variant']+scores]
    y=d.merge(fq,on=ids+['variant'],validate='m:1',suffixes=('','_FQ'))
    for c in scores:y['d_'+c]=y[c]-y[c+'_FQ']
    for c,k in zip(guards,'MW'):
        assert (abs(y['d_'+c])<=y['shift_'+k]*y['scale_'+k]+tol).all()
    return y
def learn(train,scale):
    # Only calibration errors are passed here. All conditions at the other radius are absent.
    f=train.query("method=='clip' and eps==0 and variant in ['main','split']")
    limits={}
    for c in guards:
        pair=f.pivot(index='i',columns='variant',values=c)
        assert len(pair)==35*train.r.nunique() and not pair.isna().any().any()
        limits['allow_'+c]=scale*(pair.main-pair.split).abs().median()
    z=train.query("method=='clip' and variant=='main'")
    grid=z.groupby(['eps','r'])[['d_'+c for c in scores[:3]]].median().groupby(level=0).max()
    ok=grid[(grid.d_total<=limits['allow_total']+tol)&(grid.d_profile<=limits['allow_profile']+tol)]
    assert 0. in ok.index
    best=ok.d_corner.min()
    choice=min(ok[ok.d_corner<=best+tol].index)
    return dict(eps=choice,**limits,nlimits=len(ok),train_worst=grid.loc[choice,'d_corner'])
def fit(y):
    folds=[]
    for site,p in y.groupby('site'):
        for test in train_r+[.1875]:
            train=p[(p.r>=.25)&(p.r!=test)].copy()
            train=train[ids+['variant','method','eps']+guards+['d_corner','d_total','d_profile']]
            assert test not in set(train.r)
            for mult in [0,1,2]:
                folds.append(dict(site=site,r=test,scale=mult,ntrain=train.i.nunique(),**learn(train,mult)))
    return pd.DataFrame(folds)
def select(y,folds):
    res=[]
    for r in folds.itertuples():
        f=y[(y.site==r.site)&(y.r==r.r)&(y.eps==r.eps)].copy()
        f=f[(f.method=='clip')|((f.variant=='main')&(r.scale==1))]
        f['scale']=r.scale
        f['accept']=((f.d_total<=r.allow_total+tol)&(f.d_profile<=r.allow_profile+tol)&(f.d_corner< -tol)).astype(int)
        res.append(f)
    z=pd.concat(res)
    g=[]
    for (site,r,mult,mode,method),f in z.groupby(['site','r','scale','variant','method']):
        assert len(f)==35
        row=folds[(folds.r==r)&(folds.site==site)&(folds.scale==mult)].iloc[0].to_dict()
        for col in scores:
            d=f['d_'+col]
            row[col]=d.median();row['wins_'+col]=int((d< -tol).sum())
            row['q90_'+col]=d.quantile(.90);row['max_'+col]=d.max()
        row.update(variant=mode,method=method,npass=int(f.accept.sum()),passed=int(row['corner']< -tol and
                    row['total']<=row['allow_total']+tol and row['profile']<=row['allow_profile']+tol))
        g.append(row)
    return pd.DataFrame(g),z
def contract(y):
    # The selector sees only predictions. FQ is the zero-tolerance clip fallback for all families.
    inputs=ids+['method','eps','shift_M','shift_W']
    pred=y[(y.r>=.25)&(y.variant=='main')&(y.eps<=.004)][inputs]
    choices=[]
    for method in ['clip','shrink','blend']:
        sub=pred[(pred.method==method)&(pred.eps>0)]
        fallback=pred[(pred.method=='clip')&(pred.eps==0)]
        for budget in [.25,.5,1.]:
            ok=sub[(sub.shift_M<=budget)&(sub.shift_W<=budget)]
            p=pd.concat([ok,fallback]).sort_values('eps').drop_duplicates(['i','site'],keep='last')
            assert len(p)==210
            choices.append(p[ids+['method','eps']].assign(budget=budget,family=method))
    out=pd.concat(choices).merge(y,on=ids+['method','eps'])
    out=out[(out.variant=='main')|(out.family=='clip')].copy()
    out['complies']=((out.shift_M<=out.budget+1e-10)&(out.shift_W<=out.budget+1e-10)).astype(int)
    assert out.loc[out.variant=='main','complies'].min()==1
    assert len(out)==210*3*8
    return out
def run():
    y=augment(read('cv_sweep'))
    folds=fit(y); summary,z=select(y,folds)
    l=contract(y)
    for n,df in [('cv_choices',z),('cv_summary',summary),('cv_contract',l)]:
        df=df.sort_values([j for j in ['scale','budget','family','method','variant','site','r','i']if j in df])
        df.to_csv('result/'+n+'.csv',index=False)
    print(summary.query("scale==1 and method=='clip' and variant=='main'")[['site','r','eps','allow_total','allow_profile','corner','total','profile','npass','passed']].round(6).to_string(index=False))
    print('Primary predictions',len(z),'Contract comparisons',len(l))
if __name__=='__main__':run()
