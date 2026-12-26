"""Reconstruct the worked two-section example independently of the reduced solver.
Run from S1. Uses the velocity and mask only to construct and test the requirements.
"""
from check_full6 import *
import check_start as cross
def run():
    rec=pd.read_csv('data/design.csv').query("r==.5 and S==4.25 and Re==100 and region=='rear_corner'").iloc[0]
    wet,_,_,alpha,_=cross.masks(rec.r)
    C,G,J=full_operators(wet,alpha)
    with np.load('data/means.npz',allow_pickle=False)as z:
        b,dns=np.split(z['a%d'%rec.i][1],2)
    base=dns-b
    (shift,_),_,(initial,_),_=cross.balanced_start(alpha,base.reshape(-1,1),wet)
    assert peak(C@initial)<TOL
    target=sections(base,wet)
    q=target-G@initial[:,0];outer=J@initial[:,0]
    print('defects',q[[24,25]])
    rows=[]
    for name,cols in [('one24',[24]),('one25',[25]),('pair',[24,25]),('all',list(range(N)))]:
        fixed,pe,de=solve(C,G[cols],J,target[cols],outer,None)
        t,p,d=solve(C,G[cols],J,target[cols],outer,.03)
        print(name,fixed,t)
        rows.append(dict(selected=name,threshold=fixed,peak_at_003=t,primal=max(pe,p),dual=max(de,d)))
    assert max(s['threshold'] for s in rows[:2])<1e-8
    assert abs(rows[2]['threshold']-rows[3]['threshold'])<1e-8 and rows[2]['threshold']>.03
    ref=pd.read_csv('result/v6_chains.csv').query("i==@rec.i and site=='rear' and variant=='base'").iloc[0]
    assert abs(ref.threshold-rows[2]['threshold'])<1e-9
    pd.DataFrame(rows).to_csv('result/v6_pair.csv',index=False)
if __name__=='__main__':run()
