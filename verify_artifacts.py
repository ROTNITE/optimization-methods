"""Independent audit of saved plans and CSV outputs; no optimization solver imports."""
from pathlib import Path
import csv,json,math
import numpy as np
R=Path(__file__).resolve().parent; T=1e-7

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def csvread(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def close(a,b):
    assert np.allclose(a,b,rtol=0,atol=T), (a,b)
def le(a,b):assert np.all(np.asarray(a)<=np.asarray(b)+T),(a,b)
def arr(a):return np.array(a,float)
def ver_tree(x):
    if isinstance(x,dict):
        if 'pass' in x:assert x['pass'] and max(x['residuals'].values(),default=0)<=T,x
        for v in x.values():ver_tree(v)
    elif isinstance(x,list):
        for v in x:ver_tree(v)

def check1(p,d,z):
    A,c,b,cap=map(arr,[d['A'],d['profit'],d['resources_available'],d['demand_cap']]);M=np.vstack([A,np.eye(len(c))]);sol=csvread(p/'results/solution.csv');sc={a['scenario']:a for a in csvread(p/'results/scenarios.csv')}
    for k,r in z['cases'].items():
        x=arr(r['x']); bb=arr(r['resource_limits']);y=arr(r['dual']);h=np.r_[bb,cap];le(0,x);le(M@x,h);close(c@x,-r['solver']['objective']);le(0,y);le(c,M.T@y);close(c@x,h@y);close(x*(M.T@y-c),0);close(y*(h-M@x),0);close(x,[float(a['volume']) for a in sol if a['scenario']==k]);close(c@x,float(sc[k]['profit']))
    close(-z['cases']['base']['solver']['objective'],1832+1/3)
    y=arr(z['dual_solution']);x=arr(z['cases']['base']['x']);le(0,y);le(c,M.T@y);close(np.r_[b,cap]@y,c@x)

def check2(p,d,z):
    c=arr(d['cost']);sc={a['scenario']:a for a in csvread(p/'results/scenarios.csv')};rows=csvread(p/'results/solution.csv');n,m=c.shape
    for k,r in z['cases'].items():
        s,dd,u=map(arr,[r['supply'],r['demand'],r['capacity']]);assert sc[k]['status']==r['solver']['status']
        if r['solver']['status']=='infeasible':assert sum(dd)>sum(s)+T;continue
        x=arr(r['x']);le(0,x);le(x,u);le(x.sum(1),s);close(x.sum(0),dd);close(np.sum(c*x),r['solver']['objective']);close(np.sum(c*x),float(sc[k]['cost']));close(x.ravel(),[float(a['flow']) for a in rows if a['scenario']==k]);a,b,g=map(arr,[r['supply_marginal'],r['demand_marginal'],r['capacity_marginal']]);le(a,0);le(g,0);red=c-a[:,None]-b[None,:]-g;le(0,red);close(a@s+b@dd+np.sum(g*u),np.sum(c*x));close(a*(s-x.sum(1)),0);close(g*(u-x),0);close(red*x,0)
    close(z['cases']['base']['solver']['objective'],608);x=arr(z['greedy']['x']);s=arr(d['supply']);dd=arr(d['demand']);u=arr(d['capacity']);le(0,x);le(x,u);le(x.sum(1),s);close(x.sum(0),dd);close(np.sum(c*x),z['greedy']['cost']);x=arr(z['integer']['x']);close(x,np.round(x));le(0,x);le(x,u);le(x.sum(1),s);close(x.sum(0),dd);close(np.sum(c*x),608)

def check3(p,d,z):
    f,c=map(arr,[d['fixed'],d['cost']]);sc={a['scenario']:a for a in csvread(p/'results/scenarios.csv')};rows=csvread(p/'results/solution.csv');opens=csvread(p/'results/opening.csv')
    for k,r in z['cases'].items():
        u,dd=map(arr,[r['capacity'],r['demand']]);assert sc[k]['status']=='optimal'
        for typ in ['lp','milp']:
            q=r[typ];x,y=map(arr,[q['x'],q['y']]);le(0,y);le(y,np.where(u>0,1,0));le(0,x);le(x,np.minimum(u[:,None],dd[None,:]));le(x.sum(1),u*y);close(x.sum(0),dd);close(f@y+np.sum(c*x),q['objective']);close(q['objective'],float(sc[k][typ+'_objective']));close(x.ravel(),[float(a['flow']) for a in rows if a['scenario']==k and a['formulation']==typ]);close(y,[float(a['y']) for a in opens if a['scenario']==k and a['formulation']==typ]);
            if typ=='milp':close(y,np.round(y))
        le(r['lp']['objective'],r['milp']['objective']);close(r['gap_pct'],100*(r['milp']['objective']-r['lp']['objective'])/r['milp']['objective']);close(r['milp']['objective'],load(p/'results/verification.json')[k]['enumeration']['minimum'])
    close(z['cases']['base']['milp']['objective'],589);g=z['greedy'];x,y=map(arr,[g['x'],g['y']]);u,dd=map(arr,[d['capacity'],d['demand']]);le(0,y);le(y,1);close(y,np.round(y));le(0,x);le(x.sum(1),u*y);close(x.sum(0),dd);close(f@y+np.sum(c*x),g['cost']);
    for row in z['big_m']:close(row['milp_objective'],589);le(row['lp_objective'],589)
    le(z['big_m'][2]['lp_objective'],z['big_m'][1]['lp_objective']);le(z['big_m'][1]['lp_objective'],z['big_m'][0]['lp_objective']);le(z['big_m'][0]['lp_objective'],z['big_m'][3]['lp_objective'])

def main():
    for i,func in enumerate([check1,check2,check3],1):
        p=R/f'lab{i}';d=load(p/'data.json');z=load(p/'results/details.json');assert d['N']==22 and d['variant']==1 and d['seed']==10022;ver_tree(load(p/'results/verification.json'));func(p,d,z)
        for rel in ['README.md','report.pdf','report.md','run.py','data.json','results/solver.log','results/solution.csv','results/scenarios.csv','results/verification.json']:
            assert (p/rel).stat().st_size>0,rel
        assert 'HiGHS 1.8.0' in (p/'results/solver.log').read_text(encoding='utf-8');print(f'PASS lab{i}: independent saved-plan, objective, certificate, CSV and deliverable audit')
    assert load(R/'DZ2/verification.json')['status']=='PASS';assert (R/'DZ2/ПрасоловВасилийБ24-507.pdf').stat().st_size>0
    for n in [6,10]:assert (R/f'stars/star_{n}.pdf').stat().st_size>0
    print('PASS: all deliverables, DZ2 exact verification and two starred extensions')
if __name__=='__main__':main()
