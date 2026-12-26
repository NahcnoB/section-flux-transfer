"""Run a clean offline replication from derived inputs, without modifying input data."""
from pathlib import Path
import sys,os,subprocess,hashlib
here=Path(__file__).resolve().parent
os.chdir(here)
if not __debug__:raise RuntimeError('Use Python without -O so numerical checks are active.')
for line in Path('INPUT_SHA256.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
env=os.environ.copy()
for k in ['VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:env[k]='1'
from concurrent.futures import ThreadPoolExecutor
def batch(names):
  for name in names:
    print("Running",name,flush=True)
    subprocess.run([sys.executable,"-B",name]+(["--out","result"] if name.startswith("wall_") else []),check=True,env=env)
Path("result").mkdir(exist_ok=True)
with ThreadPoolExecutor(max_workers=7) as ex:
  list(ex.map(batch,[
    ["replay.py","analysis.py","budget.py","analytic/ellipse.py","analytic/ellipse_aq.py","verify.py","divcontrol.py","divcheck.py"],
    ["wall_trace.py","wall_check.py","wall_wet.py","mac_control.py","native.py","targets.py","archive/verify_archive.py"],
    ["transport.py","transport_check.py","stress.py","decision.py"],
    ["receiver7.py","capped7.py","file7.py","sensitivity7.py","geometry7.py","audit7.py"],["cv_solve.py","cv_select.py"],["rebuild6.py"],
    ["report.py","short_grid.py","short_check.py","tie.py"],
    ["edge.py","legacy.py","shared.py","compatibility.py"]]))
batch(["report_groups.py","audit6.py"])
for job in [["check_start.py",".","--extra","--output","result/check_start.csv"],
            ["compare_start.py","result/check_start.csv","result"],
            ["check_runs.py",".","result/report_edge.csv","--output","result/report_runs.csv"],
            ["check_stencils.py",".","result/report_edge.csv","--output","result/report_stencils.csv"],
            ["find_stencils.py","."],["weights.py"],
            ["check_edge_lp.py",".","result/report_edge.csv"]]:
    subprocess.run([sys.executable,"-B"]+job,check=True,env=env)
batch(["cv_check.py","sensitivity.py"])
import numpy as np,pandas as pd
for expected in sorted(Path('reference').glob('*.csv')):
    path=Path('analytic' if expected.name.startswith('ellipse') else 'result')/expected.name
    a,b=pd.read_csv(expected),pd.read_csv(path)
    assert a.shape==b.shape and list(a)==list(b)
    for k in a:
        if pd.api.types.is_numeric_dtype(a[k]):
            np.testing.assert_allclose(a[k].to_numpy(float),b[k].to_numpy(float),rtol=1.e-8,atol=1.e-8,equal_nan=True)
        else: assert a[k].equals(b[k])
    print('Verified',expected.name,len(a),'rows')
print('PASS. NetCDF report recovery, joint caps, scalar response, grid sweep, section tolerance and boundary programs, report compatibility, staggered updates, paired scores, tolerance sweep, geometry, manufactured fields, local balance and transport tests reproduced.')
