"""Independent balanced-start and correction audit. Usage:
    python -B check_start.py PATH_TO_EXTRACTED_S1 [--extra] [--output PATH.csv]
Reads S1 data only; neither source solver nor package Python modules are used.
Run without -O.  All quantities use h=1/32, U_inf=D=1.

The prediction is reconstructed from two archived means (reference minus
residual). Once obtained, only the predicted field, proposed B and geometry
are used to form the candidate fields. The reference enters subsequent
scoring. The constant center shift replaces the predicted mean by its lift
while leaving the original fluctuations unchanged; the full instantaneous
velocity field is not claimed to be discretely balanced.
"""
import argparse
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.linalg import qr, svd
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.sparse.linalg import splu

if not __debug__:
    raise RuntimeError('Run without -O')

n, h = 64, 1/32
nc = n*n
cells = np.arange(nc).reshape(n,n)
verts = np.arange((n+1)**2).reshape(n+1,n+1)
# All vertical faces followed by all horizontal faces. First and second cell
# indices refer to the left/right or bottom/top cells; -1 marks exterior.
low = np.r_[np.pad(cells, ((0,0),(1,0)), constant_values=-1).ravel(),
            np.pad(cells, ((1,0),(0,0)), constant_values=-1).ravel()]
high = np.r_[np.pad(cells, ((0,0),(0,1)), constant_values=-1).ravel(),
             np.pad(cells, ((0,1),(0,0)), constant_values=-1).ravel()]
comp = np.repeat([0,1], n*(n+1))
pos = np.r_[verts[1:,:].ravel(), verts[:,:-1].ravel()]
neg = np.r_[verts[:-1,:].ravel(), verts[:,1:].ravel()]
internal = (low!=-1)&(high!=-1)


def maxabs(a):
    return np.max(np.abs(a), initial=0.)


def coords(z):
    return (z - n/2)*h


def phi(x,y,r):
    # Distance to a dilation of the inner square. In the interior square we
    # retain the signed distance (never needed in a crossing subinterval).
    a,b = np.abs(x)+r-.5, np.abs(y)+r-.5
    return np.where((a>0)&(b>0), np.hypot(a,b), np.maximum(a,b))-r


def masks(r):
    y,x = coords(np.indices((n,n))+.5)
    wet = phi(x,y,r)>0
    corner = wet & (np.maximum(abs(x),abs(y)) < .5)
    supp = wet & (distance_transform_edt(~corner) < 8)
    # Evaluate face endpoints plus 31 interior points, solve for crossings
    # piecewise linearly, and test normal-speed midpoints separately.
    y,x = coords(np.indices((n,n+1)))
    z = phi(x[:,:,None], y[:,:,None]+np.arange(33)*h/32, r)
    a,b = z[:,:,:-1], z[:,:,1:]
    cut = (a>0)!=(b>0)
    lengths = ((a>0)&(b>0)).astype(float)
    lengths[cut] = np.maximum(a[cut],b[cut])/np.abs((a-b)[cut])
    au = np.mean(lengths,axis=2)
    mid = z[:,:,16]
    assert np.array_equal(mid>1e-12,mid>0)
    au[(mid<=1e-12)|(au<.02)] = 0
    alpha = np.r_[au.ravel(),au.T.ravel()]
    eligible = (supp|~wet).ravel()
    selected = (alpha>0)&internal&eligible[low]&eligible[high]
    return wet.ravel(),corner.ravel(),supp.ravel(),alpha,selected


def matrices(alpha, mask):
    u,v = low[mask], high[mask]
    node = np.r_[u,v]
    k = np.tile(comp[mask],2)
    col = np.tile(np.arange(len(u)),2)
    sign = np.repeat([1.,-1.],len(u))
    ok = node>=0
    incidence = sp.coo_matrix((sign[ok],(node[ok],col[ok])),shape=(nc,len(u))).tocsr()
    D = incidence.multiply(alpha[mask][None,:]).tocsr()
    H = sp.coo_matrix((np.full(ok.sum(),.5),(node[ok]+k[ok]*nc,col[ok])),
                      shape=(2*nc,len(u))).tocsr()
    return D,H,incidence


def balanced_start(alpha, pred, wet):
    # At active boundary faces, repeat the adjacent cell. At a closed face
    # both the initial and balanced speeds vanish. Outside wet cells use 0.
    open_ = alpha>0
    D,H,I = matrices(alpha,open_)
    center = np.zeros((2,nc,pred.shape[1]))
    center[:,wet] = pred.reshape(2,wet.sum(),-1)
    lft,rgt = low[open_], high[open_]
    k = comp[open_]
    interp = .5*(center[k,np.where(lft<0,rgt,lft)] +
                 center[k,np.where(rgt<0,lft,rgt)])
    # One-sided wet-center interpolation is only a sensitivity.
    rescale = (internal[open_] & (wet[lft] ^ wet[rgt]))
    interp = np.column_stack((interp,interp*(1.+rescale[:,None])))
    # Merge vertices at the ends of every closed face. Their differences
    # carry zero flux. Fix one remaining value (constant potential gauge).
    components,lab = connected_components(
        sp.coo_matrix((np.ones((~open_).sum()),(pos[~open_],neg[~open_])),
                      shape=(verts.size,verts.size)), directed=False)
    idx = np.arange(open_.sum())
    C = sp.coo_matrix((np.r_[1/alpha[open_],-1/alpha[open_]],
                       (np.tile(idx,2),np.r_[lab[pos[open_]],lab[neg[open_]]])),
                      shape=(len(idx),components)).tocsr()[:,1:]
    # Confirm that all active cells connect to the outer boundary, giving D
    # full row rank after removing empty equations. This ensures completeness
    # of the dual basis; construction by differences ensures independence.
    g = sp.coo_matrix((np.ones(len(idx)), (np.where(lft<0,nc,lft),
                                            np.where(rgt<0,nc,rgt))),
                      shape=(nc+1,nc+1))
    _, conn = connected_components(g,directed=False)
    incident = D.getnnz(axis=1)>0
    assert (conn[:-1][incident]==conn[-1]).all()
    assert C.shape[1]==open_.sum()-incident.sum()
    assert maxabs((D@C).data)<1e-12
    f = C@splu((C.T@C).tocsc()).solve(C.T@interp)
    assert maxabs(C.T@(f-interp))<1e-10
    assert maxabs(D@f)<1e-11
    # Check increment in face speed is orthogonal to the start.
    assert maxabs(np.sum((f-interp)*f,axis=0))<1e-8
    rebuilt = H@f
    shift = rebuilt[np.tile(wet,2)]-np.tile(pred,(1,2))
    edge = np.max(abs((f-interp)[~internal[open_]]),axis=0)
    print(f'  start: {len(idx)} faces, div={maxabs(D@f)/h:.2e}, '
          f'normal={maxabs(C.T@(f-interp)):.2e}')
    return [np.split(z,2,axis=-1) for z in (shift,np.sqrt(np.mean((f-interp)**2,axis=0)),f,edge)]


def fundamental_cycles(alpha,select,incidence):
    # Primal graph. A chord has unit flux and a unique return flow on its
    # tree. A reduced incidence solve constructs all such return flows at
    # once. Unlike an incidence QR nullspace or a dual streamfunction this
    # constructs exactly one cycle per chord. Each column of Z is a speed.
    u,v=low[select],high[select]
    e = np.arange(len(u))+1
    G = sp.coo_matrix((e,(u,v)),shape=(nc,nc)).tocsr()
    tree = minimum_spanning_tree(G).tocoo()
    ei = tree.data.astype(int)-1
    assert np.array_equal(np.minimum(tree.row,tree.col),u[ei])
    assert np.array_equal(np.maximum(tree.row,tree.col),v[ei])
    _,lab = connected_components(G,directed=False)
    rows = np.ones(nc,dtype=bool)
    rows[np.unique(lab,return_index=True)[1]]=False
    assert len(ei)==rows.sum()
    rest=np.setdiff1d(e-1,ei)
    block=incidence[rows]
    flow=np.zeros((len(e),len(rest)))
    flow[rest,np.arange(len(rest))]=1.
    flow[ei]=splu(block[:,ei].tocsc()).solve(-block[:,rest].toarray())
    assert maxabs(flow)<=1. and maxabs(incidence@flow)==0.
    Z=flow/alpha[select,None]
    W,R=qr(Z,mode='economic')
    assert np.abs(np.diag(R)).min()>1.e-5
    return W


def rank_check(s):
    assert not np.any((s>1.e-11)&(s<1.e-9)),s
    return np.count_nonzero(s>1e-10)


def audit_radius(r,df,archive,geometry,limits,blocks):
    print(f'r = {r}')
    wet,corner,supp,alpha,select = masks(r)
    geom=geometry.loc[r]
    assert select.sum()==geom.faces
    assert abs(.5*alpha[select].sum()-geom.weight)<1e-9
    assert (corner.sum()==df.cells).all()
    cols = np.arange(nc)%n
    report = (np.arange(n)[:,None]==cols[None,:])*wet[None,:]*h
    toQ = lambda x:report[:,wet]@x[:wet.sum()]
    station = (np.arange(n+1)[:,None]==high[select][None,:]%n)*(
                h*alpha[select]*(comp[select]==0))[None,:]
    Q = report[:,supp]
    cw = np.tile(corner[wet],2)
    cs = np.tile(corner[supp],2)
    sw = np.tile(supp[wet],2)
    data = []
    prop = []
    for t in df.itertuples():
        j=int(t.region.startswith('rear'))
        data.append(archive[f'a{t.i}'][j])
        prop.append(archive[f'd{t.i}'][j].ravel())
    d=np.stack(data,axis=2)
    b,truth = (x.reshape(-1,len(df)) for x in np.split(d,2))
    pred=truth-b
    B=np.column_stack(prop)
    (shift,shiftwet),(face_rms,_),(initial,initialwet),(edge,_)=balanced_start(alpha,pred,wet)
    selected_open=select[alpha>0]
    focus = dict(full=B,match=B-shift[sw],corner=B[cs],wet=B,face=B)
    # 'match' is post hoc: approximate the desired raw prediction + B with
    # the lifted start + update. Both starts share the same support and
    # constraints. Only the target of the support least-squares problem changes.
    use_blocks=(blocks is not None and r>=.25)
    if use_blocks:
        segments=[(t.i,int(t.region.startswith('rear'))) for t in df.itertuples()]
        traces=np.stack([blocks[f'b{i}'][:,j].reshape(3,-1) for i,j in segments],axis=2)
        energy=np.column_stack([blocks[f'N{i}'][:,j] for i,j in segments])
        errors=np.column_stack([blocks[f'ss{i}'][:,j] for i,j in segments])
        assert maxabs(traces.mean(axis=0)-b[cw])<1e-8
        assert maxabs(energy.sum(axis=0)-df.N.to_numpy())<1e-8
        assert maxabs(errors.sum(axis=0)-df.ss.to_numpy())<1e-8
        timevar=1e4*(errors-300*h*h*np.sum(traces**2,axis=1))/energy
        assert timevar.min()>-1e-8
    qstart=toQ(shift)
    qrawerr=toQ(b)
    D,H,I=matrices(alpha,select)
    Z=fundamental_cycles(alpha,select,I)
    assert Z.shape[1]==geom.nullity
    assert maxabs(D@Z)<1.e-11 and maxabs(station@Z)<1.e-11
    G=H[np.tile(supp,2)]
    assert H[np.tile(wet&~supp,2)].nnz==0
    Qop=Q@(G@Z)[:supp.sum()]
    _,spec,Vt=svd(Qop/h,full_matrices=True)
    k=rank_check(spec)
    assert k==geom.added_Q
    restricted=Z@Vt[k:].T
    assert maxabs(Q@(G@restricted)[:supp.sum()])<1e-12
    sites=df.region.str.split('_').str[0]
    idx=pd.MultiIndex.from_arrays([df.i,sites])
    scale=1e4*h*h*(900 if r>=.25 else 1)/df.N.to_numpy()
    raw=1.e4*df.ss.to_numpy()/df.N.to_numpy()
    norm2=lambda x: np.sum(x*x,axis=0)
    var=raw-scale*norm2(b[cw])
    assert min(var)>-1.e-8
    var=np.maximum(0.,var)
    goal=b[cw]-shift[cw]
    score=lambda z: np.sqrt(var+scale*norm2(goal-z))
    rows=dict(i=df.i.to_numpy(),r=r,site=sites.to_numpy(),g=df.S.to_numpy(),
              Re=df.Re.to_numpy(),raw=np.sqrt(raw),start=score(0),wet_start=score((shiftwet-shift)[cw]),
              edge=edge,initial_change=np.sqrt(scale*norm2(shift[cw])),
              proposal=score(B[cs]-shift[cw]),fluct=np.sqrt(var),
              start_face_change=face_rms,start_qshift=np.max(abs(qstart),axis=0),
              start_qrms=np.sqrt(np.mean(qstart**2,axis=0)),
              start_qerror=np.sqrt(np.mean((qrawerr-qstart)**2,axis=0)))
    projected={}
    for label,W in [('bal',Z),('both',restricted)]:
        target=G@W
        projected[label]={}
        out={}
        # Orthogonal right singular vectors provide the minimum face-speed
        # norm tie-break since W already has orthonormal columns.
        U,s,Vt=svd(target,full_matrices=False)
        k=rank_check(s)
        assert k==W.shape[1]
        steps=['full','match']
        z={}
        for reg in steps:
            z[reg]=W@(Vt[:k].T@((U[:,:k].T@focus[reg])/s[:k,None]))
            v=G@z[reg]
            assert maxabs(target.T@(v-focus[reg]))<1.e-9
            assert maxabs(v-U[:,:k]@(U[:,:k].T@focus[reg]))<1.e-9
        z['wet']=z['full']
        # Adjacent averages of the supported field with zero dry values
        # are G.T @ B. All selected faces are interior.
        z['face']=W@(W.T@(G.T@B))
        print(f'  {label}/full rank={k}/{W.shape[1]}, s_min={s[k-1]:.5g}')
        U,s,Vt=svd(target[cs],full_matrices=False)
        k=rank_check(s)
        assert k==geom['rank_'+label]
        u=U[:,:k]
        z['corner']=W@(Vt[:k].T@((u.T@B[cs])/s[:k,None]))
        assert maxabs((G@z['corner'])[cs]-u@(u.T@B[cs]))<1e-9
        print(f'  {label}/corner rank={k}/{W.shape[1]}, s_min={s[k-1]:.5g}')
        def optimum(t):
            return np.sqrt(var+scale*norm2(t-u@(u.T@t)))
        out['original_min']=optimum(b[cw])
        assert maxabs(out['original_min']-limits.loc[idx,label].to_numpy())<1e-8
        out['proposal_min']=optimum(b[cw]-B[cs])
        out['floor']=optimum(goal)
        for region,f in z.items():
            vel=G@f
            begin=shiftwet if region=='wet' else shift
            allfaces=(initialwet if region=='wet' else initial).copy()
            allfaces[selected_open]+=f
            q0=toQ(begin)
            dq=Q@vel[:supp.sum()]
            if label=='both':assert maxabs(dq)<1.e-11
            assert maxabs(D@f)<1.e-10 and maxabs(station@f)<1.e-10
            corner_out=vel[cs]+begin[cw]
            projected[label][region]=corner_out
            out[region]=np.sqrt(var+scale*norm2(b[cw]-corner_out))
            goal_r=b[cw]-begin[cw]
            out[region+'_min']=optimum(goal_r)
            out[region+'_excess2']=scale*norm2(u@(u.T@goal_r)-vel[cs])
            assert maxabs(out[region]**2-out[region+'_min']**2-out[region+'_excess2'])<1.e-8
            out[region+'_qshift']=np.max(np.abs(dq),axis=0)
            out[region+'_qrms']=np.sqrt(np.mean(dq**2,axis=0))
            out[region+'_qerror']=np.sqrt(np.mean((qrawerr-q0-dq)**2,axis=0))
            out[region+'_fnorm']=np.sqrt(norm2(f))
            out[region+'_frms']=np.sqrt(norm2(f)/f.shape[0])
            out[region+'_fmax']=np.max(np.abs(f),axis=0)
            out[region+'_speed']=np.max(np.abs(allfaces),axis=0)
            out[region+'_vmax']=np.max(np.abs(vel),axis=0)
            out[region+'_fit']=np.sqrt(norm2((vel[cs] if region=='corner' else vel)-focus[region]))
            if use_blocks and region=='full':
                blockscores=np.sqrt(timevar+1e4*h*h*300*np.sum((traces-corner_out)**2,axis=1)/energy)
                for j,w in enumerate(blockscores):
                    out[f'block{j+1}']=w
                assert maxabs((blockscores**2*energy).sum(axis=0)/df.N.to_numpy()-out[region]**2)<1.e-8
            print(f'    {region} div={maxabs(D@f)/h:.2e}, dF={maxabs(station@f):.2e}, '
                  f'dQ={maxabs(dq):.6g}, maxspeed={maxabs(f):.6g}')
        rows.update({label+'_'+k:v for k,v in out.items()})
    rows['floor_delta']=rows['both_floor']-rows['bal_floor']
    assert min(rows['floor_delta'])>=-1e-8
    for key in focus:
        a,d=projected['bal'][key],projected['both'][key]
        rows[key+'_delta']=rows['both_'+key]-rows['bal_'+key]
        rows[key+'_separation']=np.sqrt(scale*norm2(d-a))
        assert min(rows[key+'_separation'])>0
        # Signed tie distance from scalar projection on the unit normal.
        # Positive means balance alone wins, negative means both win.
        normal=(a-d)/np.sqrt(norm2(d-a))[None,:]
        along=np.sum((b[cw]-.5*(a+d))*normal,axis=0)
        bisector=b[cw]-along[None,:]*normal
        assert maxabs(norm2(bisector-a)-norm2(bisector-d))<1.e-10
        rows[key+'_tie']=np.sqrt(scale)*along
        rows[key+'_delta2']=rows['both_'+key]**2-rows['bal_'+key]**2
        rows[key+'_cost2']=rows['both_'+key+'_min']**2-rows['bal_'+key+'_min']**2
        rows[key+'_excess2']=rows['both_'+key+'_excess2']-rows['bal_'+key+'_excess2']
        assert maxabs(rows[key+'_delta2']-2*rows[key+'_separation']*rows[key+'_tie'])<1.e-8
        assert maxabs(rows[key+'_delta2']-rows[key+'_cost2']-rows[key+'_excess2'])<1.e-8
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('s1',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--extra',action='store_true')
    opt=ap.parse_args()
    data,ref = opt.s1/'data',opt.s1/'reference'
    design = pd.read_csv(data/'design.csv',float_precision='round_trip')
    if not opt.extra:design=design[design.i<210]
    g=pd.read_csv(ref/'native_geometry.csv').set_index('r')
    limits=pd.read_csv(ref/'native_limits.csv').set_index(['i','site'])
    blocks=np.load(data/'block_stats.npz') if (data/'block_stats.npz').is_file() else None
    with np.load(data/'means.npz',allow_pickle=False) as archive:
        df=pd.concat([audit_radius(r,d,archive,g,limits,blocks)
                      for r,d in design.groupby('r')],ignore_index=True)
    if blocks is not None:blocks.close()
    assert len(df)==(280 if opt.extra else 210)
    if opt.output:df.to_csv(opt.output,index=False)
    print(df.groupby(['r','site'])[['raw','start','bal_full','both_full','full_delta',
          'bal_corner','both_corner','corner_delta','bal_floor','both_floor','floor_delta',
          'start_qshift','bal_full_qshift']].median().round(6).to_string())
    d=df[df.r>=.25]
    print(d.groupby(['r','site']).full_delta.quantile([.1,.5,.9]).unstack().to_string())
    print(df.groupby(['r','site'])[['bal_match','both_match','match_delta','full_delta2',
          'full_cost2','full_excess2','match_delta2','match_excess2']].median().round(6).to_string())
    for pred in ['full','corner','match','face','wet']:
        w=d['bal_'+pred]
        print(pred, 'bal<both',sum(w<d['both_'+pred]-1e-8),
              'bal<both floor',sum(w<d['both_'+pred+'_min']-1.e-8),
              'bal<start',sum(w<(d.wet_start if pred=='wet' else d.start)-1e-8), 'bal<raw',sum(w<d.raw-1e-8))
    print('All assertions passed.')


if __name__=='__main__':
    main()
