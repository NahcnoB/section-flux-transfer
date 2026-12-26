"""Receiver decision for a new list of reports on one of the four reference masks.
CSV columns j,target,start,allowance. Include one row per requested section.
Example: python -B screen7.py .5 example7.csv
Only fixed outer speeds, without any internal cap. Input units are U_inf D.
"""
import argparse,csv,json,math
from pathlib import Path
def screen(radius,rows):
    weights={}
    with (Path(__file__).resolve().parent/'reference/v6_chain_weights.csv').open() as fh:
        for v in csv.DictReader(fh):
            if float(v['r'])==radius:
                weights.setdefault(int(v['mode']),{})[int(v['j'])]=float(v['weight'])
    if not weights:raise ValueError("Select one of the four original radii.")
    items={}
    for row in rows:
        j=int(row['j'])
        a,b,t=[float(row[key]) for key in ['target','start','allowance']]
        if not 0<=j<64 or j in items or t<0 or not all(map(math.isfinite,[a,b,t])):
            raise ValueError('Check duplicate indices, bounds and inputs.')
        items[j]=(a-b,t)
    failed=[];minimum=0.
    for w in weights.values():
        if not w.keys()<=items.keys():continue
        demand=abs(math.fsum(y*items[j][0] for j,y in w.items()))
        space=math.fsum(abs(y)*items[j][1] for j,y in w.items())
        minimum=max(minimum,demand)
        if demand>space+1e-12:failed.append(dict(sections=list(w),required=demand,available=space))
    return dict(uniform_minimum=minimum,passes=not failed,failed=failed,maximum_retained=len(items)-len(failed))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('radius',type=float);p.add_argument('path')
    args=p.parse_args()
    with open(args.path) as f:print(json.dumps(screen(args.radius,csv.DictReader(f)),indent=2))
