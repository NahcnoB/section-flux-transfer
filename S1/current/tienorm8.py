"""Optional comparison of two denominators. Run after controls8.py in replay/."""
from sections6 import design, Grid, samples, out, np, pd, h

def run():
    rows=[]
    for r in sorted(design.r.unique()):
        s=Grid(r)
        for tag,_,dns,_ in samples(r):
            t=design[(design.i==tag['i']) & design.region.str.startswith(tag['site'])].iloc[0]
            n=900 if t.i<210 else 1
            ratio=np.sqrt(n*h*h/t.N)*np.linalg.norm(dns[:,s.c])
            assert 0<ratio<=1+1e-10
            rows.append(dict(i=t.i,site=tag['site'],mean_over_stack=ratio))
    a=pd.DataFrame(rows)
    d=pd.read_csv(out/'v8_ties.csv',float_precision='round_trip')
    d=d[d['shift']=='none'].merge(a,on=['i','site'],validate='many_to_one')
    # A constant shift occupies n time slices. Its distance relative to
    # the DNS mean differs from its distance relative to the DNS stack.
    d['signed_mean_tie']=d.signed_tie/d.mean_over_stack
    for (small,method),x in d.groupby([d.r<.25,'method']):
        for norm in ['signed_tie','signed_mean_tie']:
            for limit in [1.2,2.5]:
                s=x[norm].abs()<=limit
                print('N',len(x),method,norm,limit,'can tie',sum(s),
                      'currently worse',sum(s&(x.change>1e-8)))
    return d
if __name__=='__main__':
    run().to_csv(out/'v8_tienorm.csv',index=False)
