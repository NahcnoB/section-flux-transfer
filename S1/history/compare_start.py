"""Check output of check_start.py against S1/result/*.csv or S1/reference.

Example (run in S1):
  python -B check_start.py . --extra --output result/check_start.csv
  python -B compare_start.py result/check_start.csv result

The comparison uses no raw snapshots, project-specific paths or private files.
A reported near-zero squared minimum can be affected by subtractive cancellation
in the T=1 mean-only test. We compare squares in that special case.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError('Run without -O')

ap=ArgumentParser(description=__doc__)
ap.add_argument('independent',type=Path)
ap.add_argument('reference',type=Path)
args=ap.parse_args()
index=['i','site']
def read(path):
    return pd.read_csv(path,float_precision='round_trip')

test=read(args.independent).set_index(index,verify_integrity=True).sort_index()
assert len(test) in (210,280) and sum(test.r>=.25)==210
maxima={}
counts={}

def compare(name,ref,columns,base=test):
    orig=ref.set_index(index,verify_integrity=True).sort_index()
    if len(base)==210:
        orig=orig[orig.r>=.25]
    assert base.index.equals(orig.index)
    assert np.array_equal(base[['r','g','Re']],orig[['r','g','Re']])
    for key,refkey in columns.items():
        x,y=base[key].to_numpy(),orig[refkey].to_numpy()
        assert np.isfinite(x).all() and np.isfinite(y).all()
        cancel = (base.r.to_numpy()==.1875)&(np.abs(x)<1e-5)&(np.abs(y)<1e-5)
        if 'min' not in key and 'floor' not in key:
            cancel[:]=False
        for label,difference in (('ordinary',np.abs(x-y)[~cancel]),('near-zero T=1 squared',np.abs(x*x-y*y)[cancel])):
            if not len(difference):continue
            mx=max(difference)
            assert mx<1e-8,(name,key,refkey,mx)
            combo=name+' ('+label+')'
            maxima[combo]=max(maxima.get(combo,0.),mx)
            counts[combo]=counts.get(combo,0)+len(difference)

paired=read(args.reference/'report_paired.csv')
mapping=dict(raw='original',proposal='proposal',start='start',
             edge='edge',start_qshift='init_Q',initial_change='initial_change',
             bal_full='free',both_full='fixed',full_delta='gain',full_tie='tie',
             full_separation='separation',bal_full_qshift='free_Q')
for name,ref in [('bal','free'),('both','fixed')]:
    mapping[name+'_original_min']='original_'+ref
    mapping[name+'_proposal_min']='proposal_'+ref
    mapping[name+'_floor']='start_'+ref
compare('paired',paired,mapping)

velocity=read(args.reference/'report_velocity.csv')
relations=dict(center='full',face='face',wet='wet',match='match',matched='match',corner='corner')
for variant,part in velocity.groupby('variant'):
    if variant not in relations:
        print(f'Other variant omitted: {variant}')
        continue
    col=relations[variant]
    mapping={'wet_start' if col=='wet' else 'start':'start',
             col+'_delta':'gain',col+'_tie':'tie',col+'_separation':'separation'}
    for name,ref in [('bal','free'),('both','fixed')]:
        for field,ref_field in {'':'','_min':'_min','_qshift':'_Q','_qerror':'_Qerror',
                                '_frms':'_rms','_fmax':'_max','_speed':'_speed'}.items():
            mapping[name+'_'+col+field]=ref+ref_field
        for var in ['balance','station']:
            assert part[ref+'_'+var].abs().max()<1.e-10
    compare(variant,part,mapping)
assert {'center','wet','face'}<=set(velocity.variant)

blocks=read(args.reference/'report_blocks.csv')
assert set(blocks.block)=={1,2,3}
sample=test[test.r>=.25].copy()
gains=[]
for b,part in blocks.groupby('block'):
    a,c='bal_block'+str(b),'both_block'+str(b)
    gains.append(sample[c]-sample[a])
    sample['gain']=gains[-1]
    compare(f'block {b}',part,{a:'free',c:'fixed','gain':'gain'},sample)
sample['block_change']=np.abs(np.asarray(gains)-sample.full_delta.to_numpy()).max(axis=0)
sample['block_excess']=sample.full_delta-sample.block_change
compare('windows',paired,dict(block_change='block_change',block_excess='block_excess'),sample)

for key in maxima:
    print(f'{key}: n={counts[key]}, max absolute difference={maxima[key]:.6g}')
print(f'PASS. {sum(counts.values())} scalar values checked in the listed velocity and window comparisons.')
print('This audit does not check scalar transport, predictor training or the original DNS.')
