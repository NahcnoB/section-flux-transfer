"""Compatibility and graph checks.  Usage: python3 -B compatibility.py /path/to/S1
S1 is the extracted supplement. NumPy, pandas and SciPy are required. No original
solver, raw snapshots, network access or S1 Python modules are used. All output
is to stdout. Do not run with -O.

Test 1. On a 2 x 2 block of full cells, the mean of the four divergences is
 [sum_rows(u_E-u_W) + sum_columns(v_N-v_S)]/(2h)
when center components are half sums of the respective normal face speeds.
All internal AND external faces of the block must be fully open. Nonzero
values exclude exact representation by an aperture-balanced face field.
The test is necessary only. It concerns compatibility of whole fields. It does
not invalidate the increment-only projection calculated in Table 5.

Test 2. Independent graph calculation of the Table 5 ranks and minima using
streamfunction differences instead of a QR null space of the incidence matrix.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csgraph, csr_matrix
from scipy.ndimage import distance_transform_edt
from scipy.linalg import svd

if not __debug__:
    raise RuntimeError('Run without -O')
root = Path(sys.argv[1]) if len(sys.argv)==2 else Path('.')
h=1/32
y,x=(np.indices((64,64))-31.5)*h
yp,xp=(np.indices((65,65))-32)*h
S=(abs(x)<.5)&(abs(y)<.5)

def sdf(x,y,r):
    a,b=abs(x)-.5+r,abs(y)-.5+r
    return np.hypot(np.maximum(0,a),np.maximum(0,b))+np.minimum(0,np.maximum(a,b))-r

def vertical(r):
    # Compute openings as fluid fractions on 32 segments. Horizontal openings
    # follow by transposition about x=y. Normal-velocity nodes lie at midpoints.
    z=sdf(xp[:-1,:,None],yp[:-1,:,None]+np.linspace(0,h,33),r)
    a,b=z[:,:,:-1],z[:,:,1:]
    m=(a>0)!=(b>0)
    frac=np.where(m,np.divide(np.maximum(a,b),abs(a-b),where=m,out=np.zeros_like(a)),a>0).mean(2)
    return np.where((frac>=.02)&(z[:,:,16]>1e-12),frac,0.)

def block(mask):
    return mask[:-1,:-1]&mask[1:,:-1]&mask[:-1,1:]&mask[1:,1:]

def op(uv):
    du=np.diff(uv[0],axis=1)
    dv=np.diff(uv[1],axis=0)
    return (du[:-1,:]+du[1:,:]+dv[:,:-1]+dv[:,1:])/(2*h)

def verify_full(phi,au,av):
    # Signed distance at the center strictly larger than the half diagonal
    # is sufficient for *every* point of the square to lie outside the body.
    full=phi>h/np.sqrt(2)
    assert ((au[:,:-1]==1)&(au[:,1:]==1)&(av[:-1,:]==1)&(av[1:,:]==1))[full].all()
    # Direct four-cell check with prescribed signed speeds, including all
    # twelve distinct faces (eight perimeter and four internal faces).
    u=np.sin(17*xp[:-1]+9*yp[:-1])*(au>0)
    v=np.cos(13*xp[:,:-1]-10*yp[:,:-1])*(av>0)
    div=(np.diff(u*au,axis=1)+np.diff(v*av,axis=0))/h
    avg=(div[:-1,:-1]+div[1:,:-1]+div[:-1,1:]+div[1:,1:])/4
    err=op(((u[:,:-1]+u[:,1:])/2,(v[:-1]+v[1:])/2))-avg
    assert abs(err[block(full)]).max()<1e-12
    return full

def orth(m):
    u,s,v=svd(m,full_matrices=False)
    assert not np.any((s>1.e-11)&(s<1.e-9))
    return u[:,s>1.e-10],v[s>1.e-10,:]

def spaces(wet,corner,au,av):
    # Dual graph: merge the grid vertices at the two ends of every closed
    # face or face on which changes are forbidden. Each remaining component
    # carries one streamfunction value. A global constant is a gauge.
    support=wet&(distance_transform_edt(~corner)<8)
    ok=support|~wet
    uv=np.zeros(au.shape,dtype=bool)
    vv=np.zeros(av.shape,dtype=bool)
    uv[:,1:-1]=(au[:,1:-1]>0)&ok[:,:-1]&ok[:,1:]
    vv[1:-1,:]=(av[1:-1,:]>0)&ok[:-1,:]&ok[1:,:]
    vertices=np.arange(65**2).reshape(65,65)
    i=np.r_[vertices[:-1][~uv],vertices[:,:-1][~vv]]
    j=np.r_[vertices[1:][~uv],vertices[:,1:][~vv]]
    k,clusters=csgraph.connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(65**2,65**2)),directed=False)
    psi=csr_matrix((np.ones(65**2),(vertices.ravel(),clusters)),shape=(65**2,k))[:,1:]
    # Check dimension using cycle count on the primal graph (cells).
    cells=np.arange(64**2).reshape(64,64)
    i=np.r_[cells[:,:-1][uv[:,1:-1]],cells[:-1,:][vv[1:-1,:]]]
    j=np.r_[cells[:,1:][uv[:,1:-1]],cells[1:,:][vv[1:-1,:]]]
    ng=csgraph.connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(64**2,64**2)),directed=False,return_labels=False)
    assert k-1==len(i)-64**2+ng
    # Vertical flow from north minus south, horizontal from west minus east.
    U=psi[vertices[1:,:].ravel()]-psi[vertices[:-1,:].ravel()]
    V=psi[vertices[:,:-1].ravel()]-psi[vertices[:,1:].ravel()]
    assert U[~uv.ravel()].nnz==V[~vv.ravel()].nnz==0
    ix=np.arange(au.size).reshape(au.shape)
    iy=np.arange(av.size).reshape(av.shape)
    assert (U[ix[:,1:].ravel()]-U[ix[:,:-1].ravel()]+V[iy[1:].ravel()]-V[iy[:-1].ravel()]).nnz==0
    assert (csr_matrix((np.ones(au.size),(np.tile(np.arange(65),64),ix.ravel())))@U).nnz==0
    def mean(z,q,left,right):
        speed=z.multiply(np.divide(1.,q,where=q>0,out=np.zeros_like(q)).reshape(-1,1)).tocsr()
        return .5*(speed[left.ravel()]+speed[right.ravel()])
    u=mean(U,au,ix[:,:-1],ix[:,1:])
    v=mean(V,av,iy[:-1],iy[1:])
    B=np.vstack((u[corner.ravel()].toarray(),v[corner.ravel()].toarray()))
    Q=csr_matrix((wet.ravel().astype(float),(np.tile(np.arange(64),64),cells.ravel())))@u
    _,R=orth(Q.toarray())
    bal=orth(B)[0]
    both=orth(B-(B@R.T)@R)[0]
    return dict(faces=len(i),nullity=k-1,rank_bal=bal.shape[1],rank_both=both.shape[1],lost=bal.shape[1]-both.shape[1]),dict(bal=bal,both=both)

def main():
    a=np.load(root/'data/means.npz',allow_pickle=False)
    design=pd.read_csv(root/'data/design.csv',float_precision='round_trip')
    rg=pd.read_csv(root/'reference/native_geometry.csv').set_index('r')
    rl=pd.read_csv(root/'reference/native_limits.csv').set_index(['i','site'])
    rows=[]; errors=[]
    for r,df in design.groupby('r'):
        phi=sdf(x,y,r)
        wet=phi>0
        corner=S&wet
        au=vertical(r);av=au.T
        full=verify_full(phi,au,av)
        region=block(full&corner)
        info,spaces_r=spaces(wet,corner,au,av)
        for key,val in info.items(): assert rg.loc[r,key]==val
        print(f'r={r:.4f} full corner blocks={region.sum()} {info}')
        for t in df.itertuples():
            rear=int(t.region.startswith('rear'))
            site=['front','rear'][rear]
            err,ref=np.split(a['a%d'%t.i][rear],2)
            b=err[:,corner[wet]].ravel()
            scale=1.e4*h*h*(900 if r>=.25 else 1)/t.N
            fluct=max(0.,1.e4*t.ss/t.N-scale*(b@b))
            for key,w in spaces_r.items():
                val=np.sqrt(fluct+scale*np.linalg.norm(b-w@(w.T@b))**2)
                errors.append(abs(val-rl.loc[(t.i,site),key]))
            if r<.25: continue
            d=dict(r=r,i=t.i,g=t.S,Re=t.Re,site=site,nblock=int(region.sum()))
            for key,z in [('baseline',ref-err),('reference',ref)]:
                uv=np.zeros((2,64,64));uv[:,wet]=z
                w=op(uv)[region]
                d[key]=np.sqrt((w*w).mean())
            rows.append(d)
    assert len(errors)==560 and max(errors)<1e-8
    print(f'Table 5 graph check and extra mean set. Max abs difference over {len(errors)} minima = {max(errors):.3g} pp')
    s=pd.DataFrame(rows)
    assert len(s)==210 and (s.baseline>s.reference).all()
    print('Mean-divergence test within full corner blocks only (U_infinity / D).')
    print('Each record gives the RMS over all eligible, potentially overlapping 2 x 2 blocks.')
    print('Paired primary records:',len(s))
    print(s[['baseline','reference']].agg(['min','median','max']).to_string())
    print('Smallest ratio of predicted to reference RMS:',(s.baseline/s.reference).min())
    print('Exact balance is incompatible with the reported baseline cell means in every primary record.')
    print('This is an audit of baseline compatibility, not a rejection of the increment-space identity.')
if __name__=='__main__':
    main()
