"""Offline reproduction and verification. Python 3.10. From the extracted S1 directory."""
import os,sys,shutil,subprocess,hashlib,argparse
from pathlib import Path
if not __debug__:raise SystemExit("Use assertions")
os.chdir(Path(__file__).resolve().parent)
parser=argparse.ArgumentParser()
parser.add_argument('stage',nargs='?',default='all',choices=['all','base','new','prepare','compare'])
args=parser.parse_args()
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
def check(file):
    for v in Path(file).read_text().splitlines():
        digest,k=v.split('  ',1)
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==digest,k
check('SHA256.txt')
work=Path('replay')
paths=set()
for collection in [Path('current'),Path('history')]:
    for p in sorted(collection.rglob('*')):
        if not p.is_file() or p.name.startswith('.') or '__pycache__' in p.parts:continue
        q=work/p.relative_to(collection)
        assert q not in paths
        paths.add(q)
        q.parent.mkdir(parents=True,exist_ok=True)
        if q.exists():
            if q.read_bytes()!=p.read_bytes():raise RuntimeError('Existing input differs. Extract a fresh copy. '+str(q))
        else:shutil.copyfile(p,q)
os.chdir(work)
Path('result').mkdir(exist_ok=True)
def execute(k):
    print('Executing',k,flush=True)
    subprocess.run([sys.executable,'-B',k],check=True)
if args.stage in ['base','all']:execute('run.py')
if args.stage in ['new','all']:
    for k in ['noise8.py','policy8.py','controls8.py','scalar8.py','example8.py','modes8.py','verify8.py','tienorm8.py','tables8.py']:execute(k)
if args.stage in ['new','all','compare']:
    import numpy as np,pandas as pd
    refs=sorted(Path('results8').glob('*.csv'))
    assert refs
    for path in refs:
        a=pd.read_csv(path);b=pd.read_csv('result/'+path.name)
        assert a.shape==b.shape and list(a)==list(b)
        for k in a.columns:
            if pd.api.types.is_numeric_dtype(a[k]):
                np.testing.assert_allclose(a[k].to_numpy(float),b[k].to_numpy(float),atol=1e-8,rtol=1e-8,equal_nan=True)
            else:assert a[k].equals(b[k]),(path,k)
        print('Verified',path.name,len(a),'rows')
    print('PASS. New archive tests and sensitivity calculations.')
