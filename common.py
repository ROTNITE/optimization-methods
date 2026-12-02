"""Shared reproducibility and output helpers (not a solver)."""
from pathlib import Path
import csv,json,sys,time
import numpy as np
import scipy
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
TOL=1e-7
STATUS={0:'optimal',1:'limit',2:'infeasible',3:'unbounded',4:'solver_error'}
ROOT=Path(__file__).resolve().parent

def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,obj):
    def conv(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x))
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=conv)+'\n',encoding='utf-8')
def csv_out(path,rows):
    if not rows: raise ValueError(f'empty table {path}')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def timed(f,*args,**kwargs):
    t=time.perf_counter(); result=f(*args,**kwargs); return result,time.perf_counter()-t

def lp(c,A=None,b=None,E=None,d=None,bounds=None,method='highs-ds',verbose=True):
    return timed(linprog,c,A_ub=A,b_ub=b,A_eq=E,b_eq=d,bounds=bounds,method=method,options={'disp':verbose,'presolve':True,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
def mip(c,A,b,E,d,upper,integer,verbose=True):
    n=len(c); matrices=[]; lo=[]; hi=[]
    if A is not None: matrices.extend(A);lo.extend([-np.inf]*len(b));hi.extend(b)
    if E is not None: matrices.extend(E);lo.extend(d);hi.extend(d)
    return timed(milp,c,integrality=integer,bounds=Bounds(np.zeros(n),upper),constraints=LinearConstraint(np.array(matrices),lo,hi),options={'disp':verbose,'presolve':True,'mip_rel_gap':0.0,'time_limit':60})
def stats(r,t):
    return {'status':STATUS.get(r.status,str(r.status)),'message':str(r.message),'seconds':t,'objective':None if r.fun is None else float(r.fun),'iterations':getattr(r,'nit',None),'mip_gap':getattr(r,'mip_gap',None),'nodes':getattr(r,'mip_node_count',None),'dual_bound':getattr(r,'mip_dual_bound',None)}
def require(r):
    if r.status!=0: raise RuntimeError(f'Expected optimal: {r.message}')
def excess(a):
    a=np.asarray(a,dtype=float)
    if not np.all(np.isfinite(a)): return float("inf")
    return float(max(0,np.max(a,initial=0)))
def verify_checks(checks,obj,reported):
    checks={k:float(v) for k,v in checks.items()};checks['objective_abs_error']=abs(float(obj)-float(reported));
    return {'pass':all(np.isfinite(v) and v<=TOL for v in checks.values()),'tolerance':TOL,'objective_recomputed':float(obj),'residuals':checks}
def insist(v):
    if not v['pass']: raise AssertionError(v)
def plot_setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'axes.grid':True,'grid.alpha':.22,'font.size':10})
def savefig(path): plt.tight_layout();plt.savefig(path,bbox_inches='tight',dpi=180);plt.close()
def print_case(name): print('\n==== '+name+' ====\n',flush=True)
