"""Sensitivity to supplied totals. See NOISE_PLAN.md. Run from S1."""
from receiver7 import *
from scipy.linalg import hadamard
from scipy.fft import dct
from concurrent.futures import ProcessPoolExecutor
from itertools import product
def run8(r,scalar=False):
    t0=perf_counter()
    m=Model(r);wet,_,_,alpha,_=masks(r)
    _,H,_=matrices(alpha,alpha>0);H=csr_matrix(H[np.tile(wet,2)])
    corner=np.tile(m.s.c,2)
    bath=Bath(m,alpha)
    ii=np.ones(H.shape[1],bool);ii[m.edges]=False
    def init(z):
        p=m.P@z.ravel()
        return p,p-m.C.T@m.solve(m.C@p)
    A=h*m.G
    N=A.T-m.C.T@m.solve(m.C@A.T)
    maps={}
    for key,B in [('all',np.eye(n)),('blocks',np.kron(np.eye(16),np.ones((1,4))/4))]:
        Y=N@B.T
        L=np.linalg.solve((B@A@Y).T,Y.T).T@B
        err=max(maxabs(B@(A@L-np.eye(n))),maxabs(m.C@L))
        assert err<1e-8,err
        maps[key]=(L,B,H[corner]@L)
    smooth=dct(np.eye(n),type=2,norm='ortho',axis=0)[:4].T*np.sqrt(n/4)
    banks={'independent':np.eye(n),'smooth':smooth}
    bank=list(samples(r))
    refL={(tag['site'],tag['g'],tag['Re']):h*m.Q@dns[0] for tag,z,dns,_ in bank}
    br=[];curves=[];scores=[];checks=[]
    for j,(tag,z,dns,_) in enumerate(bank):
        p,f0=init(z);fd=init(dns)[1];k=1/tag['Re']
        rec=design[(design.i==tag['i'])&design.region.str.startswith(tag['site'])].iloc[0]
        E,V=scoring(m.s,rec,dns-z)
        ref=h*m.Q@dns[0];raw=h*m.Q@z[0];Q0=A@f0
        e0=maxabs((p-f0)[m.edges]);i0=maxabs((p-f0)[ii])
        def cornerE(f):return E((H@f).reshape(2,-1)-z)
        Estart=cornerE(f0)
        refs={s:bath.run(fd,k,s)[0] for s in ('fit','up')}
        def sc(f,s='fit'):
            w,err=bath.run(f,k,s);w0=refs[s]
            return (100*np.linalg.norm(w-w0)/np.linalg.norm(w0),100*abs(w.sum()/w0.sum()-1))
        start={s:sc(f0,s) for s in refs}
        rng=np.random.default_rng([20261226,int(tag['i']),int(tag['site']=='rear')])
        signs={}
        for name,U in banks.items():
            v=rng.choice([-1.,1.],(4,U.shape[1]))@U.T
            signs[name]=np.stack([v,-v],axis=1).reshape(8,n)
            assert maxabs(np.mean(v*v,axis=1)-1)<1e-13
        exts={'dns':ref,'own':raw}
        if 100<tag['Re']<150:
            exts['neighbors']=.5*sum(refL[tag['site'],tag['g'],tag['Re']+d] for d in (-12.5,12.5))
        for key,(L,B,R) in maps.items():
            if scalar:
                fx=f0+L@(ref-Q0)
                for name in banks:
                    DX=signs[name]@L.T
                    for sig in [0.0001,0.0003,0.001,0.003,0.01,0.03]:
                        W=fx+sig*DX
                        # Nonlinear effect. Use all signed patterns. Summaries are paired within site.
                        vals=np.array([sc(field) for field in W])
                        pp,tt=start['fit']
                        corner2=np.mean([cornerE(field)**2 for field in W])
                        assert np.max(abs((W@A.T-ref-sig*signs[name])@B.T))<1e-8
                        assert maxabs(m.C@W.T)<1e-8
                        curves.append(dict(**tag,mode=key,noise=name,sigma=sig,profile0=pp,total0=tt,
                            mean_profile=vals[:,0].mean(),mean_total=vals[:,1].mean(),mean_corner2=corner2,
                            p_first=vals[:4,0].mean(),p_last=vals[4:,0].mean(),t_first=vals[:4,1].mean(),
                            t_last=vals[4:,1].mean(),peak=maxabs(W)))
                continue
            for src,b in exts.items():
                x=L@(b-Q0);f=f0+x
                err=max(maxabs(B@(A@f-b)),maxabs(m.C@f))
                assert err<1e-8,err
                row=dict(**tag,mode=key,source=src,sigma=np.mean((b-ref)**2)**.5,raw=np.mean((raw-ref)**2)**.5,
                    requested_rms=np.mean((B@(b-ref))**2)**.5,qrms=np.mean((A@f-ref)**2)**.5,
                    q0=np.mean((Q0-ref)**2)**.5,corner0=Estart,corner=cornerE(f),
                    edge=maxabs(x[m.edges]),inside=maxabs(x[ii]),e0=e0,i0=i0,error=err)
                for scheme in refs:
                    p0,tb=start[scheme];pw,tw=sc(f,scheme)
                    row.update({scheme+'_p0':p0,scheme+'_p':pw,scheme+'_t0':tb,scheme+'_t':tw})
                scores.append(row)
            f=f0+L@(ref-Q0);E0=cornerE(f)
            if j in (0,35):
                # Independent least squares on the complete streamfunction basis.
                Z,P,G=basis(m,alpha,False)
                BZ=csr_matrix(B@(h*G))
                K=sp.bmat([[Z.T@Z,BZ.T],[BZ,None]],format='csc')
                solve=splu(K).solve
                for name,v in signs.items():
                    q=ref-Q0+.001*v[0]
                    xx=Z@solve(np.r_[np.zeros(Z.shape[1]),B@q])[:Z.shape[1]]
                    assert maxabs(xx-L@q)<1.e-7
                    checks.append(dict(**tag,mode=key,noise=name,kkt_error=maxabs(xx-L@q)))
            for name,U in banks.items():
                gain=Estart**2-E0**2
                coeff=V*np.sum((R@U)**2)
                critical=np.sqrt(max(0.,gain)/coeff)
                # Complement pairs of Hadamard rows or all smooth signs.
                design8=hadamard(n) if name=='independent' else np.array(list(product([-1.,1.],repeat=4)))
                D=design8@U.T
                E2=np.array([cornerE(f+y)**2 for y in (L@(.001*D.T)).T])
                if name=='independent':
                    E2=(E2+np.array([cornerE(f-y)**2 for y in (L@(.001*D.T)).T]))/2
                check=abs(E2.mean()-E0**2-coeff*1.e-6)
                assert check<1.e-7
                br.append(dict(**tag,mode=key,noise=name,Estart=Estart,Eclean=E0,benefit=gain,slope=coeff,
                    critical=critical,check=check,rank=U.shape[1]))
        if j%15==0:print('linear',r,j,round(perf_counter()-t0,1),flush=True)
    if scalar:return curves
    return br,scores,checks

if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:rows=list(p.map(run8,sorted(design.r.unique())))
    for ix,name in enumerate(['break','supply','verify']):
        df=pd.DataFrame([row for values in rows for row in values[ix]])
        df.to_csv(out/('v8_'+name+'.csv'),index=False)
        print(name,len(df))
