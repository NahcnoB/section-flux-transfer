"""Explicit lower bounds from unaffected consecutive wet-section runs.
Usage: python -B check_runs.py PATH_TO_S1 PATH_TO_REPORT_EDGE_CSV [--output rows.csv]
Place check_start.py in the same directory.
"""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from check_start import masks, balanced_start, n, h


def bounds(delta,eligible):
    # delta is (64, N) in units of h. Consecutive columns imply
    # 2(delta[j+1]-delta[j]) = w[j]+w[j+1], w[j] = dv_bottom - dv_top.
    # Thus any consecutive alternating difference sum gives a lower bound
    # on twice the peak change in edge speed. Maximize over all subruns.
    run_ids=np.split(np.flatnonzero(eligible),np.flatnonzero(np.diff(np.flatnonzero(eligible))!=1)+1)
    score=np.zeros(delta.shape[1])
    begin=np.full(delta.shape[1],-1,dtype=int)
    end=begin.copy()
    for run in run_ids:
        if len(run)<2:continue
        signed=np.diff(delta[run],axis=0)*(-1.)**run[:-1,None]
        prefix=np.vstack((np.zeros(delta.shape[1]),np.cumsum(signed,axis=0)))
        x,y=np.argmin(prefix,axis=0),np.argmax(prefix,axis=0)
        test=np.ptp(prefix,axis=0)/2
        best=test>score
        score[best]=test[best]
        begin[best]=run[np.minimum(x,y)[best]]
        end[best]=run[np.maximum(x,y)[best]]
    return score,begin,end


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('s1',type=Path)
    parser.add_argument('report',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    design=pd.read_csv(args.s1/'data/design.csv')
    report=pd.read_csv(args.report,float_precision='round_trip')
    if 'scope' not in report:report['scope']='all'
    out=[]
    with np.load(args.s1/'data/means.npz',allow_pickle=False) as a:
        for r,df in design[design.r>=.25].groupby('r'):
            wet,_,_,alpha,_=masks(r)
            au=alpha[:n*(n+1)].reshape(n,n+1)
            chi=wet.reshape(n,n)
            # For every open x-face incident to a column, the section weight
            # is chi and the station weight is its aperture. Check equality
            # term by term without using local balance to eliminate unknowns.
            eligible=np.ones(n,dtype=bool)
            for m in [au[:,:-1],au[:,1:]]:
                eligible&=np.all((m==0.) | (m==chi),axis=0)
            assert np.all(au[:,[0,-1]]==1.)
            assert np.all(alpha[n*(n+1):].reshape(n+1,n)[[0,-1]]==1.)
            print(f'rho={r}. Eligible={int(eligible.sum())}. Ineligible={np.flatnonzero(~eligible).tolist()}')
            q=(np.arange(n)[:,None]==(np.flatnonzero(wet)%n)[None,:]).astype(float)
            fields=np.stack([a[f'a{t.i}'][int(t.region.startswith("rear"))] for t in df.itertuples()],axis=2)
            b,truth=(u.reshape(-1,len(df)) for u in np.split(fields,2))
            scopes=report.scope.unique()
            raw=truth-b
            inp=np.column_stack((raw,truth)) if 'dns' in scopes else raw
            (shift,_),_,_,_=balanced_start(alpha,inp,wet)
            defects=-q@shift[:wet.sum()]
            for scope in scopes:
                mask=eligible.copy()
                if scope=='inner':mask[:16]=mask[48:]=False
                if scope=='outer':mask[16:48]=False
                delta=defects[:,len(df):] if scope=='dns' else defects[:,:len(df)]
                lb,x,y=bounds(delta,mask)
                frame=pd.DataFrame(dict(i=df.i.to_numpy(),site=df.region.str.split('_').str[0].to_numpy(),
                                  r=r,scope=scope,run_lb=lb,begin=x,end=y))
                out.append(frame)
    merged=report.merge(pd.concat(out),on=['i','site','r','scope'],validate='one_to_one')
    assert len(merged)==len(report)
    merged['gap_run']=merged.min_peak-merged.run_lb
    merged['tight']=abs(merged.gap_run)<1e-8
    merged['ratio_run']=merged.run_lb/merged.min_peak
    print(merged.groupby(['scope','r','site'])[['min_peak','run_lb','ratio_run','gap_run']].median().round(7).to_string())
    print(merged.groupby(['scope','r','site'])[['tight']].sum().to_string())
    print(merged.groupby('scope').gap_run.agg(['min','max','median']).to_string())
    print('Most frequent maximizing subruns')
    print(merged.groupby(['scope','r','begin','end']).size().sort_values(ascending=False).head(20).to_string())
    assert merged.gap_run.min()>-1e-8
    if args.output:merged.drop(columns=['begin','end']).to_csv(args.output,index=False)
    print('PASS. The analytical lower bounds do not exceed the LP upper bounds.')


if __name__=='__main__':main()
