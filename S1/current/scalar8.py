"""Nonlinear error response from the prespecified paired sign patterns."""
from noise8 import *
def work(r):
    return run8(r,True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:rows=list(p.map(work,sorted(design.r.unique())))
    df=pd.DataFrame([r for g in rows for r in g])
    df.to_csv(out/'v8_scalar.csv',index=False)
    print(len(df),'averages of eight patterns')
