"""From work/eight or the author audit folder. Reconstruct printed table rows from the CSV records."""
from pathlib import Path
import numpy as np,pandas as pd,json
p=Path(__file__).resolve().parent
e=p.parent/'evidence'; saved=e.exists()
if not saved and (p/'result').exists():e=p/'result';saved=True
o=p/'tables';o.mkdir(exist_ok=True)
def read(k):
 f=(e if saved else p/'S1'/('result' if k.startswith('v8_') else 'reference'))/(k+'.csv')
 if not f.exists() and not k.startswith('v8_') and (p/'reference').is_dir():f=p/'reference'/f.name
 return pd.read_csv(f,float_precision='round_trip')
def v(k):return read('v8_'+k)
M={};rows={}
def row(tag,label,values,fmt=None):
 if fmt is None:fmt=['d']*len(values)
 if isinstance(fmt,str):fmt=fmt.split()
 assert len(fmt)==len(values)
 store=rows.setdefault(tag,[])
 cells=[label]
 for j,(val,fm) in enumerate(zip(values,fmt)):
    name=tag+str(len(store)+1)+'_'+str(j)
    M[name]=int(val) if fm=='d' else float(val)
    cells.append('{'+name+':'+fm+'}')
 store.append(cells)
def stat(k,x):M[k]=int(x) if isinstance(x,(int,np.integer)) else float(x)
def select(x,extra=False):
 return x[x.r<.25] if extra else x[x.r>=.25]
keys=['i','site']
a=v('tolerance');d=v('recovery');f=v('dnsfiles');r=read('v7_receiver');b=read('v7_caps');s=v('supply')
for who,label in [('base','Prediction'),('dns','DNS')]:
 for code,t in [('paper','Projection'),('alt','Exterior only'),('store','Storage fit')]:
    z=select(a.query('kind==@who'))
    w=z[code+'_rel']*100
    row('starts',label+' & '+t,[w.min(),w.max(),sum(w<=1),sum(w<=3),sum(w<=5),sum(z[code]<=.005),sum(z[code+'_single']<=.03),sum(z[code]<=.03)],'.3f .3f d d d d d d')
for c,desc in zip(['exact','abs005','abs030','file1','file2','file3'],['Exact','Within 0.005','Within 0.03','Step 0.1','Step 0.01','Step 0.001']):
 vals=[]
 for ext in [False,True]:
    xx=select(b.query('case==@c'),ext);d0=select(f.query('case==@c'),ext)
    vals.extend([sum(xx.edge_min<1e-10),sum(xx.edge_min<=xx.e0+1e-10),xx.both.sum(),d0.fixed.sum(),d0.outer.sum(),d0.both.sum()])
 row('files',desc,vals)
for ext in [False,True]:
 for (site,rho),x in select(r,ext).groupby(['site','r']):
    start=x.query("method=='Start'").sort_values('i')
    vals=[start.corner.median(),start.profile_fit.median()]
    for m in ['Energy','Edge']:
        u=x.query("method==@m and case=='file2'").sort_values('i')
        assert np.array_equal(u.i,start.i)
        vals.extend(np.median(u[['corner','profile_fit']].values-start[['corner','profile_fit']].values,axis=0))
    row('effects',site.title()+' & '+('0.1875' if ext else f'{rho:.3f}'),vals,'.2f .3f .3f .3f .3f .3f')
def diff(ext,start,target,digits,method):
 u=select(d,ext).query('start==@start')
 y=u.query('method=="Start"').set_index(keys).sort_index()
 z=u.query('target==@target and digits==@digits and method==@method').set_index(keys).sort_index()
 assert z.index.equals(y.index)
 cols=['corner','qrms']+[k+'_'+start for k in ['profile_fit','profile_up','total_fit','total_up']]
 return (z[cols]-y[cols]).values
for ext in [False,True]:
 for start,title in [('paper','Projection'),('store','Storage fit')]:
    for method in ['Energy','Edge']:
        delta=diff(ext,start,'own',2,method)
        counts=np.sum(delta>1e-8,axis=0)
        row('counts',('70' if ext else '210')+' & '+title+' & '+method,counts)
 for digits,title in [(-1,'Exact'),(2,'Two places')]:
    for method in ['Energy','Edge']:
        vals=[]
        for source in ['own','dns']:
            w=diff(ext,'paper',source,digits,method)
            vals.extend(np.median(w[:,[0,2,4]],axis=0))
        row('targets',('70' if ext else '210')+' & '+title+' & '+method,vals,['.3f']*6)
D=v('policy').set_index(keys).sort_index()
for extra in [False,True]:
 g,means,sub=[select(D.query('mode==@m'),extra) for m in ['all','blocks','sparse']]
 assert g.index.equals(means.index) and means.index.equals(sub.index)
 z=g.where(g.used,means,axis=0)
 for name,data in [('All 64',g),('16 means',means),('16 selected',sub),('Two stages',z)]:
    take=data[data.used]
    gains=take[['corner','fit_p','up_p','fit_t','up_t']].values-take[['corner0','fit_p0','up_p0','fit_t0','up_t0']].values
    both=sum((gains[:,0]<-1e-8)&(gains[:,1]<-1e-8))
    row('policy',str(len(data))+' & '+name,[len(take),*(gains<-1.e-8).sum(axis=0),both,*np.median(gains[:,:2],axis=0)],'d d d d d d d .3f .3f')
 if not extra:
    stat('served',z.used.sum());stat('eligible',len(z));stat('lookup',sum(g.used));stat('added',sum(z.used)-sum(g.used))
    stat('dualwin',both);stat('skipped',len(z)-sum(z.used))
    stat('profiledrop',-(z.fit_p-z.fit_p0).median());stat('cornerdrop',-(z.corner-z.corner0).median())
 z.reset_index().to_csv(o/('policy70.csv' if extra else 'policy126.csv'),index=False)
g=select(a.query("kind=='base'"));dn=select(a.query("kind=='dns'"));z=v('break')
stat('maxres',a.query("kind=='dns'").cell.max());stat('minres',a.query("kind=='base'").cellplain.min())
stat('prop',sum(g.paper<=.03));stat('alone',sum(g.paper_single<=.03))
stat('rejected',M['alone']-M['prop'])
stat('sumax',sum(g.paper<=.005))
stat('rmin',g.paper_rel.min()*100);stat('rmax',dn.paper_rel.max()*100)
q=v('scalar')
for label,k in [('a','all'),('b','blocks')]:
 for model,l in [('i','independent'),('s','smooth')]:
    sub=select(z.query('mode==@k and noise==@l'))
    a0=label+model
    stat('cross_'+a0,sub.critical.median());stat('better_'+a0,sum(sub.critical>.003))
    s0=select(q.query('mode==@k and noise==@l and sigma==.003'))
    stat('sc_'+a0,sum(s0.mean_profile<s0.profile0));stat('pd_'+a0,(s0.mean_profile-s0.profile0).median())
stat('patterns',len(q)*8);stat('peaks',q.peak.max())
stat('width',len(q.query('r>=.25 and mode=="all" and noise=="independent" and sigma==.003')))
stat('maxkkt',v('verify').kkt_error.max());stat('maxcheck',z.check.max())
stat('negative',sum(g['paper']>0));stat('allpoints',len(a)//2)
v6=read('v6_cases').query('r>=.25').pivot(index=keys,columns='variant',values='t')
stat('wallup',sum(v6.other>v6.base));stat('poolbefore',v6.base.median());stat('poolafter',v6.other.median())
grid=read('v7_geo_masks');stat('unique',grid.mask_id.nunique());stat('cut',grid[grid.cutoff==.02].mask_id.nunique());stat('cutadd',M['unique']-M['cut'])
ties=select(v('ties').query('shift=="none"'))
for m in ['Energy','Edge']:
 x=ties.query('method==@m').signed_tie.abs()
 stat('tie'+m,x.median());stat('below'+m,sum(x<.1))
# Breakpoint, nonlinear transport and budget curves, with separate site sets.
detailed=[];caps=[]
for second in [False,True]:
 z0=select(z,second)
 for (mode,noise,sigma),s in select(q,second).groupby(['mode','noise','sigma']):
    u=z0[(z0['mode']==mode)&(z0.noise==noise)]
    assert len(s)==len(u)
    detailed.append(dict(n=len(s),mode=mode,noise=noise,sigma=sigma,lower_E2=int((u.critical>sigma).sum()),
        lower_profile=int((s.mean_profile<s.profile0).sum()),lower_release=int((s.mean_total<s.total0).sum()),
        median_profile_pp=(s.mean_profile-s.profile0).median(),median_release_pp=(s.mean_total-s.total0).median(),
        lower_profile_first=int((s.p_first<s.profile0).sum()),lower_profile_last=int((s.p_last<s.profile0).sum())))
 for k,u in select(v('policy'),second).groupby('mode'):
    for scale in [.25,.5,.75,1.,1.25,1.5,2.]:
        caps.append(dict(n=len(u),mode=k,scale=scale,pass_both=int((u.ratio<=scale).sum())))
pd.DataFrame(detailed).to_csv(o/'noise_summary.csv',index=False)
pd.DataFrame(caps).to_csv(o/'budget_summary.csv',index=False)
s=select(v('supply').query('mode=="all" and source=="neighbors"'))
for k in ['sigma','raw','q0','e0','i0']:stat('med_'+k,s[k].median())
stat('neigh_better',sum(s.sigma<s.q0));stat('neigh_c',sum(s.corner<s.corner0));stat('neigh_p',sum(s.fit_p<s.fit_p0))
stat('neigh_ok',sum((s.edge<=s.e0)&(s.inside<=s.i0)))
x=pd.read_csv(o/'policy126.csv')
x['both']=(x.corner<x.corner0-1.e-8)&(x.fit_p<x.fit_p0-1.e-8)
stat('allcircles',sum((x['mode']=='all')&x.used&(x.r==.5)))
for loc,u in x.groupby('site'):
 stat(loc+'win',u.both.sum());stat(loc+'used',u.used.sum())
stat('pairwin',x.groupby('i').both.min().sum());stat('npair',x.i.nunique())
stat('checks',len(v('policy_check')));stat('maxlp',v('policy_check').gap.abs().max())
for m in ['Energy','Edge']:
 xx=ties.query('method==@m').signed_tie.abs()
 stat(m+'12',sum(xx<=1.2));stat(m+'25',sum(xx<=2.5))
stat('steps',len(v('verify')));stat('joint02',sum(g.paper<=.02));stat('sep02',sum(g.paper_single<=.02))
stat('ncond',g.i.nunique());stat('tick64',int(v('break')['rank'].max()))
for i,h0 in enumerate([.02,.03,.04]):stat('grid'+str(i+2),sum((g.paper>h0)&(g.paper_single<=h0)))
stat('panel',len(select(z.query("mode=='all' and noise=='independent'"),True)))
stat('axis',.5)
for name,lines in rows.items():
 res=[]
 for i,line in enumerate(lines):
    if (i in {'starts':[3],'files':[3],'effects':[6],'counts':[4],'targets':[4],'policy':[4]}[name]):res.append(r'\midrule')
    nums=[x.format(**M) for x in line[1:]]
    res.append(' & '.join([line[0]]+['$'+x+'$' if x.startswith('-') else x for x in nums])+r'\\')
 (o/(name+'.tex')).write_text('\n'.join(res)+'\n')
(o/'metrics.json').write_text(json.dumps(M,indent=2));(o/'rows.json').write_text(json.dumps(rows,indent=2))
