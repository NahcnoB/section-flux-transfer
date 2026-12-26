from pathlib import Path
import numpy as np, pandas as pd,json
base=Path('result')
read=lambda x:pd.read_csv(base/('report_'+x+'.csv'),float_precision='round_trip')
p,v,w,t=map(read,('paired','velocity','blocks','scalar'))
q=p.loc[p.r>=.25].copy()
grp=['site','r']
assert [len(x)for x in (q,v,t,w)]==[210,840,1890,630]
summ=[]
for (site,r),g in q.groupby(grp):
    e=pd.Series(dict(site=site,r=r))
    for k in ['original','original_free','original_fixed','proposal','proposal_free','proposal_fixed','start','start_free','start_fixed','free','fixed','gain','tie','block_change','block_excess','total_gain','total_change','total_excess','profile_gain','profile_change','profile_excess','init_Q','free_Q','edge','initial_change']:
        e[k]=g[k].median()
    e['q10'],e['q90']=g.gain.quantile([.1,.9])
    for k in ['gain','block_excess','total_excess','profile_excess']:
        e['n_'+k]=int(sum(g[k]>1e-8))
    for k in ['original','proposal','start']:
        e[k+'_change']=np.median(g[k+'_fixed']-g[k+'_free'])
    for d in ['start','free','fixed']:
        e['wins_'+d]=int(sum(g[d]+1e-8<g.original))
    e['vs_start']=int(sum(g.free+1e-8<g.start))
    e['vs_floor']=int(sum(g.free+1e-8<g.start_fixed))
    e['strong']=int(e.block_excess>1e-8 and max(e.total_excess,e.profile_excess)>1e-8)
    summ.append(e)
s=pd.DataFrame(summ)

assert sum(s.strong)==4
a=read('shared').merge(t[t.scheme=='fit'],on=['i','site','method'],validate='1:1')
assert len(a)==630
for k in ['total','profile']:assert abs(a[k+'_x']-a[k+'_y']).max()<1.e-8
assert p.loc[p.r>=.25,'init_Q'].min()>p.loc[p.r>=.25,'free_Q'].max()
assert (q.start<q.original).all() and (q.free>q.start_fixed).all()
assert sum(q.gain>1e-8)==sum(q.block_excess>1e-8)==144
match=read('legacy').query("r>=.25 and variant=='matched'")
assert len(match)==210 and sum(match.free+1.e-8<match.fixed_min)==137
e=read('edge').query("scope=='all'")
assert len(e)==210 and e.min_peak.min()>.06 and abs(e.gap).max()<1e-8
s.to_csv(base/'report_groups.csv',index=False)
print(s[['site','r','gain','block_excess','total_excess','profile_excess','strong']].to_string(index=False))
