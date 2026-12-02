"""LP resource allocation; independent primal/dual checks and scenario analysis."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
HERE=Path(__file__).resolve().parent; OUT=HERE/'results'; OUT.mkdir(exist_ok=True)
def model(data,b=None):
    A=np.array(data['A']); c=np.array(data['profit']); b=np.array(data['resources_available'] if b is None else b,float); cap=np.array(data['demand_cap'],float)
    return c,np.vstack([A,np.eye(len(c))]),np.r_[b,cap]
def independent(data,b,x,value):
    A=np.array(data['A']);c=np.array(data['profit']);cap=np.array(data['demand_cap'])
    return verify_checks({'nonnegative':excess(-x),'resource':excess(A@x-b),'demand_upper':excess(x-cap)},c@x,value)
def dual(c,M,rhs,x,y):
    v=verify_checks({'dual_nonnegative':excess(-y),'dual_feasible':excess(c-M.T@y),'complementary_rows':excess(abs(y*(rhs-M@x))),'complementary_columns':excess(abs(x*(M.T@y-c)))},rhs@y,c@x);insist(v);return v
def main():
    d=load(HERE/'data.json'); b=np.array(d['resources_available'],float); c,M,rhs=model(d)
    print_case('base preliminary'); base,bt=lp(-c,M,rhs);require(base); y=-base.ineqlin.marginals; idx=int(np.argmax(y[:4])); second=int(np.argsort(-y[:4],kind='stable')[1]);
    cases={'base':b.copy(),'deficit':b.copy(),'stress':b.copy(),'marginal_plus_one':b.copy()};cases['deficit'][idx]*=.8;cases['stress'][idx]*=.6;cases['stress'][second]*=.8;cases['marginal_plus_one'][idx]+=1
    rows=[];plans=[];checks={};records={}; dual_rows=[]
    for name,bb in cases.items():
        print_case(name); cc,MM,rr=model(d,bb);r,t=lp(-cc,MM,rr);require(r);val=-r.fun;x=r.x;v=independent(d,bb,x,val);insist(v);yy=-r.ineqlin.marginals;dv=dual(cc,MM,rr,x,yy);checks[name]={'primal':v,'dual':dv}; records[name]={'solver':stats(r,t),'x':x,'resource_limits':bb,'resource_used':MM[:4]@x,'dual':yy,'reduced_cost':cc-MM.T@yy};
        rows.append({'scenario':name,'profit':val,'change':val+base.fun,'linear_prediction':float(y[:4]@(bb-b)),'seconds':t,'status':'optimal'})
        for product,amount in zip(d['products'],x):plans.append({'scenario':name,'product':product,'volume':amount})
    # Solve dual independently, as separate HiGHS optimization; full strong-duality certificate.
    print_case('star: separate dual'); dr,dt=lp(rhs,-M.T,-c);require(dr);dv=dual(c,M,rhs,base.x,dr.x);checks['star_separate_dual']=dv
    for i,(name,limit,used,yy) in enumerate(zip(d['resources']+[f'Спрос: {p}' for p in d['products']],rhs,M@base.x,y)):dual_rows.append({'constraint':name,'rhs':limit,'used':used,'slack':limit-used,'shadow_price':yy,'separate_dual_price':dr.x[i]})
    csv_out(OUT/'solution.csv',plans);csv_out(OUT/'scenarios.csv',rows);csv_out(OUT/'shadow_prices.csv',dual_rows);dump(OUT/'verification.json',checks);dump(OUT/'details.json',{'cases':records,'critical_resource':idx,'second_resource':second,'dual_solver':stats(dr,dt),'dual_solution':dr.x})
    # Exact basis interval derived from the active constraints, with independent endpoint checks.
    G=np.vstack([M,-np.eye(len(c))]); h=np.r_[rhs,np.zeros(len(c))]
    active=np.flatnonzero(abs(h-G@base.x)<=TOL)
    if len(active)!=len(c):raise RuntimeError('Expected nondegenerate base vertex')
    rhs_direction=np.eye(len(h))[idx]; direction=np.linalg.solve(G[active],rhs_direction[active]); slack=h-G@base.x; slope=rhs_direction-G@direction
    low=max((-v/a for v,a in zip(slack,slope) if a>TOL),default=-np.inf)
    high=min((-v/a for v,a in zip(slack,slope) if a<-TOL),default=np.inf)
    sensitivity=[]
    for delta in [low-1,low,low/2,0,high/2,high,high+1]:
        bb=b.copy();bb[idx]+=delta;cc,MM,rr=model(d,bb);print_case(f'basis sensitivity delta={delta:g}');sr,st=lp(-cc,MM,rr);require(sr);sv=-sr.fun;insist(independent(d,bb,sr.x,sv));prediction=float(-base.fun+y[idx]*delta);inside=low-TOL<=delta<=high+TOL
        if inside:assert abs(prediction-sv)<=TOL
        else:assert sv<prediction-TOL
        sensitivity.append({'delta_hours':delta,'hours':bb[idx],'actual_profit':sv,'predicted_profit':prediction,'in_basis_range':inside,'error':sv-prediction})
    csv_out(OUT/'sensitivity.csv',sensitivity);dump(OUT/'sensitivity.json',{'resource':idx,'delta_min':low,'delta_max':high,'dx_db':direction,'active_rows':active,'absolute_min':b[idx]+low,'absolute_max':b[idx]+high,'experiments':sensitivity})
    # Extra exercise: comparable DS/IPM on identical base model, median of 5 solves.
    bench=[]
    for method in ['highs-ds','highs-ipm']:
        times=[];its=[]
        for k in range(5):
            print_case(f'extra {method} {k}');r,t=lp(-c,M,rhs,method=method);require(r);insist(independent(d,b,r.x,-r.fun));assert abs(r.fun-base.fun)<=TOL;times.append(t);its.append(r.nit)
        bench.append({'method':method,'median_seconds':float(np.median(times)),'iterations_each':str(its),'objective':float(-r.fun)})
    csv_out(OUT/'algorithm_comparison.csv',bench)
    plot_setup();labels=['База','Дефицит','Стресс']; fig,ax=plt.subplots(figsize=(7,4));xx=np.arange(len(d['products']));w=.25
    for i,name in enumerate(['base','deficit','stress']):ax.bar(xx+(i-1)*w,records[name]['x'],w,label=labels[i])
    ax.set_xticks(xx,d['products']);ax.set_ylabel('Партии');ax.legend();savefig(OUT/'production.png')
    fig,ax=plt.subplots(figsize=(7,3.8));ax.barh(d['resources'],y[:4]);ax.set_xlabel('Теневая цена, тыс. руб. / ед. ресурса');savefig(OUT/'shadow_prices.png')
    print('PASS lab1',flush=True)
if __name__=='__main__':main()
