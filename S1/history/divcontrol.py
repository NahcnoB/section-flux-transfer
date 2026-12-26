"""Compact static corrections preserving the cellwise common-face divergence.
Control(s) consumes a Grid from analysis. No reference velocity enters apply().
"""
import numpy as np
from scipy import linalg, sparse


def _rank(sig):
    if np.any((sig > 1.e-11) & (sig < 1.e-9)):
        raise ArithmeticError('numerical rank requires review')
    return int(np.sum(sig > 1.e-10))


class Control:
    """Project both components with Dd=0, or Dd=0 together with Qd_u=0."""
    def __init__(self, s):
        self.ix = s.ix.copy()
        self.corner = np.tile(s.c[s.ix], 2)
        ids = np.tile(s.ix, 2)
        # All affected faces have both centers strictly inside the patch.
        y, x = np.nonzero(s.W)
        edge = min(s.W.shape)
        assert min(y[s.ix].min(), x[s.ix].min()) >= 2
        assert max(y[s.ix].max(), x[s.ix].max()) <= edge-3
        h = 1./32.
        D = s.div[:,ids].tocsr() * h
        D.eliminate_zeros()
        D = D[D.getnnz(axis=1) > 0]
        self.D = D
        def horizontal(name):
            op = s.obs[name][:,s.ix] / h
            return sparse.hstack([op, sparse.csr_matrix(op.shape)], format='csr')
        self.Q = horizontal('Q')
        self.F = horizontal('F')
        # A rank-revealing factorization is amortized over all proposals.
        U, R, _ = linalg.qr(D.T.toarray(), mode='economic', pivoting=True)
        self.U = U[:,:_rank(np.abs(np.diag(R)))].copy(order='F')
        U = self.U
        assert np.max(np.abs(D@U@U.T - D.toarray())) < 1.e-10
        # Find only those section rows not already imposed by D.
        q = self.Q.toarray() - (self.Q@U)@U.T
        _, w, vt = linalg.svd(q, full_matrices=False)
        V = vt[:_rank(w)].T
        if V.shape[1]:
            V = linalg.qr(V-U@(U.T@V), mode='economic')[0]
        self.V = V
        self.F_row_error = float(np.max(np.abs(self.F.toarray()-(self.F@U)@U.T)))
        self.Q_row_error = float(np.max(np.abs(q-(q@V)@V.T)))
        assert max(self.F_row_error,self.Q_row_error) < 1.e-10
        self.ranks = {'D':U.shape[1], 'DQ':U.shape[1]+V.shape[1]}
        self.dofs = {k:D.shape[1]-v for k,v in self.ranks.items()}

    def apply(self, B):
        """B has shape (2, n_support). Each output has shape (2, n_wet)."""
        assert B.shape == (2,self.ix.sum())
        b = np.asarray(B,dtype=float).ravel()
        d = b-self.U@(self.U.T@b)
        dq = d-self.V@(self.V.T@d)
        out = {}
        for name,a in [('D',d),('DQ',dq)]:
            z = np.zeros((2,len(self.ix)))
            z[:,self.ix] = a.reshape(B.shape)
            out[name] = z
        return out

    def local(self):
        """Rows on corner DOFs that cannot be changed by any exterior completion."""
        out = {}
        for name,R in [('D',self.U),('DQ',np.column_stack((self.U,self.V)))]:
            a = R[~self.corner]
            _,sing,v = linalg.svd(a,full_matrices=(a.shape[0]<a.shape[1]))
            G = v[_rank(sing):] @ R[self.corner].T
            assert np.allclose(G@G.T,np.eye(len(G)),rtol=0,atol=1.e-10)
            out[name] = G
        return out


def run():
    from analysis import Grid, h, rms
    import pandas as pd
    from pathlib import Path
    data, ref, result = map(Path, ('data','reference','result'))
    result.mkdir(exist_ok=True)
    fields = np.load(data/'means.npz')
    design = pd.read_csv(data/'design.csv',float_precision='round_trip')
    expected = pd.read_csv(ref/'flux.csv').set_index(['i','site','method'])
    rows, ranks, olddiff = [], [], 0.
    for r, records in design.groupby('r'):
        s=Grid(r)
        op=Control(s)
        local=op.local()
        c=s.c
        locked={k:len(z) for k,z in local.items()}
        assert locked['DQ']-locked['D']==len(s.strips)
        # The union of D's local constraints and the interior strip sums
        # spans exactly the local constraints of DQ on these four grids.
        strips=np.zeros((len(s.strips),2*int(c.sum())))
        for j,p in enumerate(s.strips.values()):
            strips[j,np.searchsorted(np.flatnonzero(c),p)]=1/np.sqrt(len(p))
        stack=np.vstack((local['D'],strips))
        sigma=linalg.svdvals(stack)
        assert _rank(sigma)==locked['DQ']
        resid=float(np.max(np.abs(stack-(stack@local['DQ'].T)@local['DQ'])))
        assert resid<1.e-10
        ranks.append(dict(r=r,n=op.D.shape[1],D=op.ranks['D'],DQ=op.ranks['DQ'],
            free_D=op.dofs['D'],free_DQ=op.dofs['DQ'],locked_D=locked['D'],
            locked_DQ=locked['DQ'],strips=len(strips),sigma_min=sigma.min(),
            row_error=resid,F_from_D=op.F_row_error,Q_from_DQ=op.Q_row_error))
        for rec in records.itertuples(index=False):
            i=rec.i
            site=rec.region.split('_')[0]
            j=int(site=='rear')
            T=900 if i<210 else 1
            b,truth=np.split(fields['a%d'%i][j],2,axis=0)
            B=fields['d%d'%i][j]
            inc=op.apply(B)
            base=s.apply(B)
            scale=1.e4*h*h*T/rec.N
            e=b[:,c].ravel()
            variance=max(0.,1.e4*rec.ss/rec.N-scale*np.sum(e**2))
            for name,d in {**{k:base[k] for k in ['base','B','SQ','FQ','AQ']},**inc}.items():
                z=d[:,c].ravel()
                error=np.sqrt(variance+scale*np.sum((e-z)**2))
                vals=dict(error=error,div=rms(s.div@(d-b).ravel()))
                for k,A in s.obs.items():
                    vals[k]=rms(A@(d[0]-b[0]))
                    vals['delta'+k]=rms(A@d[0])
                if name in base:
                    a=expected.loc[(i,site,name)]
                    olddiff=max(olddiff,max(abs(v-a[k]) for k,v in vals.items()))
                quantities={k+'max':float(np.max(abs(s.obs[k]@d[0]))) for k in ['Q','F']}
                quantities['Dmax']=float(np.max(abs(s.div@d.ravel())))
                quantities['Smax']=max(abs(d[0,p].sum())for p in s.strips.values())
                if name in inc:
                    G=local[name]
                    H=np.sqrt(variance+scale*np.sum((G@e)**2))
                    eq=abs(error**2-H**2-scale*np.sum((e-z-G.T@(G@e))**2))
                    assert eq<1.e-8 and np.max(abs(G@z))<1.e-10
                    assert max(quantities['Fmax'],quantities['Dmax'])<1.e-10
                    if name=='DQ':
                        assert max(quantities['Smax'],quantities['Qmax'])<1.e-10
                    q=d[:,s.ix]
                    quantities['dot']=abs(np.sum((B-q)*q))
                    assert quantities['dot']<1.e-10
                    quantities['static']=H
                rows.append(dict(i=i,r=r,g=rec.S,Re=rec.Re,site=site,method=name,**vals,**quantities))
    assert olddiff<1.e-8
    print('Maximum absolute S1 reference difference',olddiff)
    x=pd.DataFrame(rows)
    info=pd.DataFrame(ranks)
    x.to_csv(result/'divcontrol.csv',index=False)
    info.to_csv(result/'divgeometry.csv',index=False)
    print(info.to_string(index=False))
    print(x[x.method.isin(['D','DQ'])].groupby('method')[['Fmax','Qmax','Dmax','Smax','dot']].max())
    for site in ['front','rear']:
        for r in [0.,.25,.375,.5,.1875]:
            y=x[(x.site==site)&((x.r>=.25)if r==0 else(x.r==r))]
            E=y.pivot(index='i',columns='method',values='error')
            H=y.pivot(index='i',columns='method',values='static')
            assert (H.DQ+1.e-8>=H.D).all()
            print(site,r,'E',E.median().round(4).to_dict(),'H',H[['D','DQ']].median().round(4).to_dict(),
                  'D<DQ, D<H_DQ, SQ<H_DQ, D<FQ, FQ<DQ, SQ<D, DQ<base',
                  [int((a+1.e-8<b).sum()) for a,b in [(E.D,E.DQ),(E.D,H.DQ),(E.SQ,H.DQ),(E.D,E.FQ),
                    (E.FQ,E.DQ),(E.SQ,E.D),(E.DQ,E.base)]])
            if r in [0.,.1875]:
                print(y.groupby('method')[['Q','F','A','I','div','deltaQ','deltaF']].median().to_string())
    print('PASS. Compact divergence controls and local restrictions verified.')


if __name__=='__main__':
    run()
