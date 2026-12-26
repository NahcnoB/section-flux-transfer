"""Post hoc boundary control for the fitted wet-mask transport comparison."""
from report import *
def run():
    a=np.load(data/'means.npz')
    rows=[]
    for r,f in pd.read_csv(data/'design.csv',float_precision='round_trip').groupby('r'):
        if r<.25:continue
        s=Grid(r)
        L=Lift(s,r)
        m=Mesh(s.W,h)
        for t in f.itertuples(index=False):
            j=int(t.region.startswith('rear'))
            b,dns=np.split(a['a%d'%t.i][j],2)
            B=a['d%d'%t.i][j]
            base=dns-b
            _,z0,_=L.start(base)
            _,e0,_,_=m.repair(z0)
            ft,et,_,_=m.repair(dns)
            wt=m.solve(ft,et,1/t.Re)[0]
            rhs=m.H@ft+m.count(m.b,e0)
            feq=ft-m.H.T@np.r_[0.,m.lu.solve(rhs[1:])]
            assert abs(m.H@feq+m.count(m.b,e0)).max()<1.e-11
            we=m.solve(feq,e0,1/t.Re)[0]
            for k in ('start','free','fixed'):
                z=z0 if k=='start' else z0+L.update(B,k)[1]
                ff,e,_,_=m.repair(z)
                assert abs(e-e0).max()<1e-12
                w=m.solve(ff,e,1/t.Re)[0]
                def err(q,v):return 100*np.linalg.norm(q-v)/np.linalg.norm(v)
                rows.append(dict(i=t.i,r=r,g=t.S,Re=t.Re,site=['front','rear'][j],method=k,
                    total=err(w.sum(),wt.sum()),profile=err(w,wt),
                    total_eq=err(w.sum(),we.sum()),profile_eq=err(w,we),
                    boundary_total=err(we.sum(),wt.sum()),boundary_profile=err(we,wt)))
    df=pd.DataFrame(rows)
    df.to_csv(results/'report_shared.csv',index=False)
    print(df.groupby(['site','r','method'])[['total','total_eq','profile','profile_eq','boundary_total','boundary_profile']].median().to_string())
if __name__=='__main__':run()
