"""Initialization, target quality, DNS transmission and reference perturbations.
From S1 run python -B controls8.py. No simulation or predictor fitting.
The plan and column definitions are in CONTROLS_PLAN8.md and CONTROLS8.md.
"""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from scipy.sparse import bmat, identity
from scipy.linalg import eigh
from receiver7 import (np,pd,h,n,out,csr_matrix,splu,Model,design,samples,
                       masks,matrices,basis,Bath,scoring,quadratic,reduce,maxabs)
from sections6 import runlp
from capped7 import bounded
from chains6 import constraints
from short_grid import short_shifts

def storage(m,H,eps):
    """Minimize center residual squared + eps times squared distance from provisional faces."""
    nf=H.shape[1]
    kkt=splu(bmat([[H.T@H+eps*identity(nf),m.C.T],[m.C,None]]).tocsc())
    def solve(z):
        p=m.P@z.ravel()
        rhs=np.r_[H.T@z.ravel()+eps*p,np.zeros(m.C.shape[0])]
        u=kkt.solve(rhs)
        f=u[:nf]
        y=H.T@(H@f-z.ravel())+eps*(f-p)+m.C.T@u[nf:]
        assert max(maxabs(m.C@f),maxabs(y))<1e-9
        return f
    return solve

def check_rank(Z,H,r):
    # Singular values of H restricted to ker(C), in the face Euclidean norm.
    A=H@Z; B=(Z.T@Z).toarray(); A=(A.T@A).toarray(); k=len(B)
    vals=[eigh(A,B,subset_by_index=[i,i],eigvals_only=True)[0] for i in (0,k-1)]
    assert 0.<vals[0]<=vals[1]<=1.+1e-12
    return dict(r=r,dimension=k,sigma_min=np.sqrt(vals[0]),sigma_max=np.sqrt(vals[1]))

def tolerance(m,W,z,f,g,u,p):
    # A prescribed alternative exterior fixes the boundary sums, but still
    # allows arbitrary internal circulations. Its interior need not be chosen.
    total=m.Q@z[0]
    req=abs(total)
    assert np.min(req)>0.
    q=total-m.G@f
    e=p[m.edges]
    alt=e-m.sign*(m.sign@e)/len(e)
    left,right,below,above=np.split(alt-f[m.edges],4)
    assert abs(left.sum()-right.sum()+below.sum()-above.sum())<1e-9
    qa=q-left.sum()-m.A@(below-above)
    row={}
    Z=m.fixed_mat.copy();Z[:,-1]=-np.tile(req,2)
    alone=(W!=0).sum(axis=1)==1
    for key,v in [('paper',q),('alt',qa),('store',total-m.G@g),('plain',total-m.G@u)]:
        # Normalize tiny RHS values before using finite LP tolerances.
        scale=max(maxabs(v),1.e-14)
        rhs=v/scale
        d=m.fixed(rhs)[0]*scale
        rel=runlp(np.r_[np.zeros(m.B.shape[1]),1.],Z,np.r_[rhs,-rhs])[0].fun*scale
        t=m.peak(rhs)[0]*scale
        assert abs(d-h*maxabs(W@v))<1e-9
        assert abs(rel-maxabs((W@v)/(abs(W)@req)))<1e-9
        row[key]=d;row[key+'_rel']=rel;row[key+'_t']=t
        row[key+'_single']=h*maxabs(W[alone]@v)
    return row,alt

def dns_requests(m,screen,tag,ref,fd,p,inside):
    """Each DNS field uses its own initialization and its own two budgets."""
    e0=maxabs((p-fd)[m.edges]);i0=maxabs((p-fd)[inside])
    cap=np.where(inside,i0,e0)
    solve=screen(cap)
    Q0=h*m.G@fd
    proper=None
    for name,digits,delta in [('exact',0,0.),('abs005',0,.005),('abs030',0,.03),
                              ('file1',1,.05),('file2',2,.005),('file3',3,.0005)]:
        target=ref
        if digits:
            scale=10**digits
            target=np.rint(ref*scale)/scale
            delta-=1.e-8
        q=(target-Q0)/h
        same=h*maxabs(q)<=delta+1.e-11
        fixed=m.fixed(q)[0]
        t,_,err=m.peak(q,delta)
        if digits or proper is None:
            bmin,check=solve(q)
            if not digits:proper=(bmin,check)
        else:bmin,check=proper
        outer=t<=e0+1.e-10
        both=bmin<=delta+1.e-10
        assert not both or outer
        assert not same or both
        assert (fixed<=delta+1.e-10)==(t<=1.e-10)
        assert abs(t-e0)>1.e-10 and (delta==0 or abs(bmin-delta)>1.e-10)
        yield dict(**tag,case=name,delta=delta,e0=e0,i0=i0,unchanged=int(same),
                   fixed=int(t<=1.e-10),outer=int(outer),both=int(both),
                   fixed_min=fixed,edge_min=t,cap_min=bmin,error=max(err,check))

def ties(tag,m,rec,z,dns,f0,x,H,before,after,method,shifts):
    # Changes in the reference alone. Keep both candidate fields unchanged.
    corner=m.s.c
    a=(H@f0).reshape(2,-1)[:,corner]-z[:,corner]
    b=(H@x).reshape(2,-1)[:,corner]
    resid=(dns-z)[:,corner]
    ref=dns[:,corner]
    vol=(900 if tag['r']>=.25 else 1)*h*h
    scale=100*np.sqrt(vol/rec.N)
    sep=np.linalg.norm(b)*scale
    if sep==0:
        assert abs(before-after)<1.e-9
        return [dict(**tag,method=method,shift='none',separation=0.,signed_tie=np.nan,
                     move=0.,directional=0.,start=before,repair=after,change=after-before)]
    margin=(after**2-before**2)/(2*sep)
    # A closed form from mean residuals, independent of fluctuating sums.
    assert abs(margin-scale*np.sum((a-resid+.5*b)*b)/np.linalg.norm(b))<1.e-8
    sign=b/(scale*np.linalg.norm(b))
    change={'none':0*b,'tie':sign*margin}
    if tag['r']==.5 and tag['g']==5 and tag['Re']==150:
        site=int(tag['site']=='rear')
        change.update({k:v[site][:,corner] for k,v in shifts.items() if not k.startswith('base')})
        change['short_base']=shifts['base'][site][:,corner]-ref
    rows=[]
    for label,d in change.items():
        den=rec.N+vol*np.sum(d*(d+2*ref))
        def score(j):
            y=j-d
            return 100*np.sqrt(max(0.,(rec.ss+vol*np.sum(y*(y-2*resid)))/den))
        v,w=score(a),score(a+b)
        directional=scale*np.sum(d*b)/np.linalg.norm(b)
        assert abs((w*w-v*v)*den/rec.N-2*sep*(margin-directional))<1.e-7
        if label=='none':assert max(abs(v-before),abs(w-after))<1.e-8
        if label=='tie':assert abs(w-v)<1.e-8
        rows.append(dict(**tag,method=method,shift=label,separation=sep,signed_tie=margin,
                         move=np.linalg.norm(d)*scale,directional=directional,
                         start=v,repair=w,change=w-v))
    return rows

def compute(r):
    tic=perf_counter()
    m=Model(r);W=constraints(m.R)
    wet,_,_,alpha,_=masks(r)
    _,H,_=matrices(alpha,alpha>0);H=csr_matrix(H[np.tile(wet,2)])
    mat=[basis(m,alpha,k) for k in (False,True)]
    Z,_,G=mat[0]
    rank=check_rank(Z,H,r)
    factory,nterm=bounded(m,alpha,Z,G)
    rank['terminals']=nterm
    mini,_=reduce(m);bath=Bath(m,alpha)
    nf=H.shape[1]
    inside=np.ones(nf,bool);inside[m.edges]=False
    store=storage(m,H,1.e-6);plain=storage(m,H,0.)
    shifts=short_shifts()
    # Direct equality-constrained least-norm update on ker(C).
    N=m.G.T-m.C.T@m.solve(m.C@m.G.T)
    S=np.linalg.pinv(m.G@N)
    assert maxabs((m.G@N)@S-np.eye(n))<1.e-8
    tables=dict(rank=[rank],tolerance=[],confirm=[],recovery=[],dnsfiles=[],ties=[])
    for j,(tag,z,dns,_) in enumerate(samples(r)):
        rec=design[(design.i==tag['i'])&design.region.str.startswith(tag['site'])].iloc[0]
        E,_=scoring(m.s,rec,dns-z)
        k=1/tag['Re'];ref=h*m.Q@dns[0];raw=h*m.Q@z[0]
        fields={}
        for kind,w in [('base',z),('dns',dns)]:
            p=m.P@w.ravel();f=p-m.C.T@m.solve(m.C@p)
            g=store(w);u=plain(w)
            row,alt=tolerance(m,W,w,f,g,u,p)
            fields[kind]=p,f,g,u,alt
            tables['tolerance'].append(dict(**tag,kind=kind,**row,
                cell=maxabs(H@g-w.ravel()),cellpaper=maxabs(H@f-w.ravel()),
                cellplain=maxabs(H@u-w.ravel()),cellrms=np.mean((H@u-w.ravel())**2)**.5,
                plain_store=maxabs(g-u),bal=maxabs(m.C@g)))
        p0,startp,startg,_,alt=fields['base']
        pdns,fd,gd,_,dalt=fields['dns']
        ed=gd[m.edges];ef=startp[m.edges]
        tables['confirm'].append(dict(**tag,edge=maxabs(ef-ed),edge_alt=maxabs(alt-ed),
            edge_rms=np.mean((ef-ed)**2)**.5,edge_alt_rms=np.mean((alt-ed)**2)**.5,
            paper_edge=maxabs(fd[m.edges]-ed),alt_edge=maxabs(dalt-ed),paper_all=maxabs(fd-gd)))
        tables['dnsfiles'].extend(dns_requests(m,factory,tag,ref,fd,pdns,inside))
        fds={'paper':fd,'store':gd}
        refs={(a,s):bath.run(f,k,s)[0] for a,f in fds.items() for s in ('fit','up')}
        for start,f0 in [('paper',startp),('store',startg)]:
            e0=maxabs((p0-f0)[m.edges]);i0=maxabs((p0-f0)[inside]);Q0=h*m.G@f0
            def score(x):
                f=f0+x;out=h*m.G@f
                d=dict(edge=maxabs(x[m.edges]),inside=maxabs(x[inside]),
                       qrms=np.mean((out-ref)**2)**.5,
                       corner=E((H@f).reshape(2,-1)-z),bal=maxabs(m.C@f))
                assert d['bal']<1.e-8
                for s in ('fit','up'):
                    w,_=bath.run(f,k,s)
                    for a in fds:
                        w0=refs[a,s]
                        d[f'profile_{s}_{a}']=100*np.linalg.norm(w-w0)/np.linalg.norm(w0)
                        d[f'total_{s}_{a}']=100*abs(w.sum()/w0.sum()-1)
                return d
            base=dict(**tag,start=start,e0=e0,i0=i0,raw_rms=np.mean((raw-ref)**2)**.5,raw_max=maxabs(raw-ref))
            before=score(np.zeros(nf))
            tables['recovery'].append(dict(**base,target='none',digits=0,method='Start',t=0.,**before))
            for target,want in [('own',raw),('dns',ref)]:
                q=(want-Q0)/h
                x=N@(S@q)
                t=m.peak(q)[0]
                assert maxabs(m.G@x-q)<1e-7 and maxabs(m.C@x)<1e-8
                assert t<=maxabs(x[m.edges])+1.e-8
                tables['recovery'].append(dict(**base,target=target,digits=-1,
                                               method='Energy',t=t,**score(x)))
                # Include the exact Edge comparator for the baseline initialization.
                if start=='paper':
                    assert t>1.e-10
                    x,_=quadratic(m,mat,q,0.,t,False)
                    assert abs(t-maxabs(x[m.edges]))<1.e-7
                    tables['recovery'].append(dict(**base,target=target,digits=-1,
                                                   method='Edge',t=t,**score(x)))
                delta=.005-1e-8;q=(np.rint(want*100)/100-Q0)/h;d=delta/h
                t,_,_=m.peak(q,delta);t=0. if t<1e-10 else t
                same=maxabs(q)<=d+1e-11;inner=0. if t or same else mini(q,d)[0]
                for method in ('Energy','Edge'):
                    if same:x=np.zeros(nf)
                    else:
                        cap=None if method=='Energy' else (t or inner)
                        x,_=quadratic(m,mat,q,d,cap,cap is not None and not t)
                    after=score(x)
                    assert np.array_equal(np.rint(h*m.G@(f0+x)*100),np.rint(want*100))
                    if method=='Edge':
                        assert abs(t-after['edge'])<1.e-7
                        if t==0.:assert abs(inner-after['inside'])<1.e-7
                    tables['recovery'].append(dict(**base,target=target,digits=2,
                                                   method=method,t=t,inner=inner,same=same,**after))
                    if start=='paper' and target=='own':
                        tables['ties'].extend(ties(tag,m,rec,z,dns,f0,x,H,before['corner'],
                                                   after['corner'],method,shifts))
        for start,f0 in fds.items():
            e0=maxabs((pdns-f0)[m.edges]);i0=maxabs((pdns-f0)[inside]);Q0=h*m.G@f0
            delta=.005-1.e-8;q=(np.rint(ref*100)/100-Q0)/h
            t,_,_=m.peak(q,delta);t=0. if t<1e-10 else t
            same=maxabs(q)<=delta/h+1e-11;inner=0. if t or same else mini(q,delta/h)[0]
            tables['recovery'].append(dict(**tag,start=start,target='dnsfile',digits=2,
                   method='Screen',t=t,inner=inner,same=same,e0=e0,i0=i0))
        if j%10==0:print(r,j,round(perf_counter()-tic,2),flush=True)
    return tables

def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(compute,sorted(design.r.unique())))
    for key in records[0]:
        df=pd.DataFrame([x for result in records for x in result[key]])
        df.to_csv(out/('v8_'+key+'.csv'),index=False)
        print(key,len(df),flush=True)

if __name__=='__main__':main()
