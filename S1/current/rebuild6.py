"""Recalculate all current section experiments. Only derived arrays are needed."""
from pathlib import Path
import os,sys,subprocess
os.chdir(Path(__file__).resolve().parent)
for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
for task in ['sections6','controls6','limits6','repair6','internal6','check_inside6','check_full6','chains6','pair6']:
    subprocess.run([sys.executable,'-B',task+'.py'],check=True)
