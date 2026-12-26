"""Packing and independent verification of two-cap decisions."""
from receiver7 import *
from chains6 import constraints
from scipy.io import netcdf_file

def packed(raw,res,digits):
    target=out/('packed_%s_%d.nc'%(res,digits))
    scale=np.float64(10.**(-digits))
    code=np.rint(raw/scale)
    assert np.all(abs(code)<32767)
    with netcdf_file(target,'w') as ncfile:
        ncfile.createDimension('record',len(raw))
        ncfile.createDimension('section',n)
        item=ncfile.createVariable('Q','h',('record','section'))
        item.scale_factor=scale;item.add_offset=np.float64(0.)
        item[:]=code.astype('int16')
    with netcdf_file(target,'r',mmap=False,maskandscale=True) as ncfile:
        physical=ncfile.variables['Q'][:].copy()
        assert maxabs(physical-code*scale)<1e-14
    return np.rint(physical/scale)

def exchange():
    # Re-read and compare packed integers after an independent file round trip.
    data=np.load(out/'exchange.npz')
    rec=[]
    for i in [1,2,3]:
        ref=packed(data['source'],'source',i)
        for key in ['Start','Energy','Edge']:
            if key!='Start' and i!=2:continue
            Q=data[key]
            back=packed(Q,key,i)
            for tag,a,b in zip(data['tags'],ref,back):
                rec.append(dict(i=int(tag[0]),site=str(tag[1]),method=key,digits=i,match=int(sum(a==b))))
            if key!='Start':assert (ref==back).all()
    df=pd.DataFrame(rec);df.to_csv(out/'v7_exchange.csv',index=False)
    print('Packed round trips',len(df))

def run():
    caps=pd.read_csv(out/'v7_caps.csv',float_precision='round_trip')
    rows=[];checks=[]
    for r in sorted(design.r.unique()):
        m=Model(r);W=constraints(m.R)
        N=m.C.shape[1]
        obj=np.r_[np.zeros(N),1.]
        D=sp.hstack([m.C,csr_matrix((len(m.C.indptr)-1,1))],format='csr')
        G=sp.csr_matrix(np.c_[np.r_[m.G,-m.G],-np.ones(2*n)])
        for tag,z,_,_ in samples(r):
            p=m.P@z.ravel();f0=p-m.C.T@m.solve(m.C@p)
            raw=h*m.Q@z[0];Q0=h*m.G@f0
            packedq=np.rint(raw*100)/100
            q=(packedq-Q0)/h
            rr=caps[(caps.i==tag['i'])&(caps.site==tag['site'])&(caps.case=='file2')].iloc[0]
            delta=rr.delta
            # Characterize maximal subsets. Choose one omission per failed component.
            failed=h*abs(W@q)>delta
            drop=np.argmax(abs(W[failed]),axis=1)
            keep=np.ones(n,bool);keep[drop]=False
            assert len(drop)==(~keep).sum()
            A=np.vstack([m.B[keep],-m.B[keep]])
            s=linprog(np.zeros(m.B.shape[1]),A_ub=A,b_ub=delta/h+np.r_[q[keep],-q[keep]],
                bounds=(None,None),method='highs-ds')
            assert s.success
            assert maxabs((m.B@s.x-q)[keep])*h<=delta+1e-10
            t0=m.peak(q,.005)[0]
            assert (t0<=rr.e0)==(rr.edge_min<=rr.e0)
            assert (t0<1e-10)==(rr.edge_min<1e-10)==(not failed.any())
            assert np.array_equal(np.rint(raw/.01),np.rint(raw*100))
            match=int(sum(np.rint(Q0/.01)==np.rint(raw/.01)))
            assert match<=keep.sum()
            rows.append(dict(**tag,match=match,retain=keep.sum(),omitted=len(drop),
                    released='j'+'.'.join(map(str,drop)),unguarded=t0,fixed=h*maxabs(W@q)))
            if rr.edge_min>rr.e0:continue
            limits=np.full(N,rr.i0);limits[m.edges]=rr.e0
            bounds=np.vstack([np.c_[-limits,limits],[0,np.inf]])
            res=linprog(obj,A_ub=G,b_ub=np.r_[q,-q],A_eq=D,b_eq=np.zeros(D.shape[0]),bounds=bounds,
                    method='highs-ipm',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10,'ipm_optimality_tolerance':1e-11})
            assert res.success,res.message
            err=abs(h*res.fun-rr.cap_min)
            assert err<1e-8 and (rr.cap_min<=.005)==rr.both
            checks.append(dict(**tag,delta=rr.delta,full=res.fun*h,compressed=rr.cap_min,error=err))
    for key,arr in [('subset',rows),('direct',checks)]:
        df=pd.DataFrame(arr);df.to_csv(out/('v7_'+key+'.csv'),index=False)
        print(key,len(df))
if __name__=='__main__':exchange();run()
