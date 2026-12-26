"""Post hoc signed distance to a tie and perturbation of one reference.
Only the error is recomputed, not the frozen predictions or increments."""
from report import np,pd,Grid,Lift,h,data,results
from short_grid import short_shifts
def run():
    a=np.load(data/'means.npz')
    s=Grid(.5)
    L=Lift(s,.5)
    rows=[]
    shifts=short_shifts()
    main=pd.read_csv(results/'report_paired.csv').query('i==34').set_index('site')
    for t in pd.read_csv(data/'design.csv',float_precision='round_trip').query('i==34').itertuples():
        j=int(t.region.startswith('rear'))
        site=['front','rear'][j]
        b,dns=np.split(a['a34'][j],2)
        base=dns-b
        B=a['d34'][j]
        f,z,_=L.start(base)
        x,y=[(z-base+L.update(B,k)[1])[:,s.c] for k in ['free','fixed']]
        u=y-x
        V=900*h*h
        scale=100*np.sqrt(V/t.N)
        tie=main.loc[site,'tie']
        to_tie=tie*u/np.linalg.norm(u)/scale
        for name,d in dict(none=base*0,**{k:v[j] for k,v in shifts.items() if 'base' not in k},short_base=shifts['base'][j]-dns,tie=np.zeros_like(base)).items():
            e=d[:,s.c] if name!='tie' else to_tie
            N=t.N+V*np.sum(e*(e+2*dns[:,s.c]))
            def score(w):
                p=w-e
                return 100*np.sqrt((t.ss+V*np.sum(p*(p-2*b[:,s.c])))/N)
            E,Q=score(x),score(y)
            distance=scale*np.linalg.norm(e)
            directional=scale*np.sum(e*u)/np.linalg.norm(u)
            check=(Q*Q-E*E)*N/t.N
            assert abs(check-2*scale*np.linalg.norm(u)*(tie-directional))<1e-8
            if name=='tie':assert abs(Q-E)<1e-10
            if name=='none':assert abs(Q-E-main.loc[site,'gain'])<1e-9
            rows.append(dict(i=t.i,site=site,shift=name,reference_ratio=N/t.N,norm=distance,
                signed_shift=directional,signed_tie=tie,free=E,fixed=Q,gain=Q-E))
    df=pd.DataFrame(rows)
    df.to_csv(results/'report_tie.csv',index=False)
    print(df.to_string(index=False))
if __name__=='__main__':run()
