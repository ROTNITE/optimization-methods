"""Run each lab in a subprocess so native HiGHS stdout is preserved."""
from pathlib import Path
import argparse,subprocess,sys,platform
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--lab',type=int,choices=[1,2,3]);p.add_argument('--regenerate',action='store_true');a=p.parse_args()
    if a.regenerate:subprocess.run([sys.executable,str(ROOT/'generate.py')],check=True,cwd=ROOT)
    for n in ([a.lab] if a.lab else [1,2,3]):
        lab=ROOT/f'lab{n}';out=lab/'results';out.mkdir(exist_ok=True)
        with (out/'solver.log').open('w',encoding='utf-8') as f:
            f.write(f'Python {sys.version}\nPlatform {platform.platform()}\n');f.flush();env=dict(__import__('os').environ,PYTHONUNBUFFERED='1',PYTHONUTF8='1');r=subprocess.run([sys.executable,str(lab/'run.py')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env)
        if r.returncode:raise SystemExit(f'Lab {n} failed: {out / "solver.log"}')
        print(f'Lab {n}: PASS; {out / "solver.log"}',flush=True)
    # Reports are regenerated from measured outputs, if present.
    if (ROOT/'build_reports.py').exists():subprocess.run([sys.executable,str(ROOT/'build_reports.py')]+(['--lab',str(a.lab)] if a.lab else []),check=True,cwd=ROOT)
if __name__=='__main__':main()
