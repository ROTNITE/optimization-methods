"""Capacitated transportation LP; separate primal/dual checks, heuristic, stress tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import networkx as nx
HERE=Path(__file__).resolve().parent; OUT=HERE/'results'; OUT.mkdir(exist_ok=True)
def model(s,d,u):
    n,m=u.shape; S=np.repeat(np.eye(n),m,axis=1); D=np.tile(np.eye(m),(1,n)); return S,D,list(zip(np.zeros(n*m),u.ravel()))
def independent(x,s,d,u,c,value):
    return verify_checks({'nonnegative':excess(-x),'capacity':excess(x-u),'supply':excess(x.sum(1)-s),'demand_balance':excess(abs(x.sum(0)-d))},np.sum(x*c),value)
def greedy(s,d,u,c):
    s=s.copy(); d=d.copy(); x=np.zeros_like(c,dtype=float)
    for i,j in sorted(np.ndindex(c.shape),key=lambda q:(c[q],q)):
        v=min(s[i],d[j],u[i,j]); x[i,j]=v;s[i]-=v;d[j]-=v
    return x,d

def main():
    data=load(HERE/'data.json');s=np.array(data['supply'],float);d=np.array(data['demand'],float);u=np.array(data['capacity'],float);c=np.array(data['cost'],float);n,m=c.shape
    def solve(s,d,u):
        S,D,bounds=model(s,d,u);return lp(c.ravel(),S,s,D,d,bounds)
    print_case('base preliminary');r,_=solve(s,d,u);require(r);x=r.x.reshape(c.shape); busiest=np.unravel_index(np.argmax(x),c.shape); saturated=np.argwhere((u-x)<TOL);congest=tuple(saturated[0]) if len(saturated) else busiest
    fail=u.copy();fail[busiest]=0;over=u.copy();over[congest]*=.5;growth=d*1.2
    cases={'base':(s,d,u),'congestion':(s,d,over),'arc_failure':(s,d,fail),'demand_plus20':(s,growth,u),'stress':(s*.9,growth,fail)}
    rows=[];plans=[];checks={};records={}
    for name,(ss,dd,uu) in cases.items():
        print_case(name);rr,t=solve(ss,dd,uu);rec={'solver':stats(rr,t),'supply':ss,'demand':dd,'capacity':uu}; row={'scenario':name,'status':STATUS[rr.status],'cost':None,'cost_change':None,'seconds':t,'total_supply':sum(ss),'total_demand':sum(dd)}
        if rr.status==0:
            xx=rr.x.reshape(c.shape);val=rr.fun;check=independent(xx,ss,dd,uu,c,val);insist(check);checks[name]=check;row.update(cost=val,cost_change=val-r.fun);rec.update(x=xx,supply_marginal=rr.ineqlin.marginals,demand_marginal=rr.eqlin.marginals,capacity_marginal=rr.upper.marginals.reshape(c.shape))
            for i,j in np.ndindex(c.shape):plans.append({'scenario':name,'warehouse':data['warehouses'][i],'store':data['stores'][j],'flow':xx[i,j],'capacity':uu[i,j],'unit_cost':c[i,j]})
        elif rr.status==2:
            rec['infeasible_certificate']={'total_demand':sum(dd),'total_supply':sum(ss),'deficit':sum(dd)-sum(ss)};assert sum(dd)>sum(ss)+TOL
        else:raise RuntimeError(rr.message)
        rows.append(row);records[name]=rec
    # Check dual of base: min c x, supply <=, demand =, upper bounds <=.
    b=records['base'];a=np.array(b['supply_marginal']);beta=np.array(b['demand_marginal']);gamma=np.array(b['capacity_marginal']);reduced=c-a[:,None]-beta[None,:]-gamma;dualval=a@s+beta@d+np.sum(gamma*u)
    dv=verify_checks({'dual_supply_sign':excess(a),'dual_upper_sign':excess(gamma),'dual_feasibility':excess(-reduced),'comp_supply':excess(abs(a*(s-x.sum(1)))),'comp_capacity':excess(abs(gamma*(u-x))),'comp_arc':excess(abs(reduced*x))},dualval,r.fun);insist(dv);checks['dual']=dv
    # Dual multipliers are supporting slopes; at a kink left/right derivatives can differ.
    prices=[]
    for i,j in saturated:
        for delta in [-1,-.01,.01,1]:
            uu=u.copy();uu[i,j]+=delta;print_case(f'capacity sensitivity {i+1},{j+1} delta={delta:g}');rr,tt=solve(s,d,uu);require(rr);xx=rr.x.reshape(c.shape);insist(independent(xx,s,d,uu,c,rr.fun));pred=float(gamma[i,j]*delta);change=float(rr.fun-r.fun);assert change>=pred-TOL
            assert change*delta<=TOL
            prices.append({'warehouse':data['warehouses'][i],'store':data['stores'][j],'marginal':float(gamma[i,j]),'delta_capacity':delta,'predicted_change':pred,'actual_change':change,'seconds':tt})
    csv_out(OUT/'capacity_sensitivity.csv',prices)
    # Greedy baseline; if necessary, restore remaining demand by residual augmenting paths (BFS), not cost optimization.
    (gx,remaining),gt=timed(greedy,s,d,u,c);raw=gx.copy();raw_missing=float(sum(remaining));repaired=False
    if raw_missing>TOL:
        start=time.perf_counter();G=nx.DiGraph();source='source';sink='sink'
        for i in range(n):G.add_edge(source,('w',i),capacity=int(round(s[i]-gx[i].sum())))
        for j in range(m):G.add_edge(('m',j),sink,capacity=int(round(remaining[j])))
        for i,j in np.ndindex(c.shape):
            G.add_edge(('w',i),('m',j),capacity=int(round(u[i,j]-gx[i,j])));G.add_edge(('m',j),('w',i),capacity=int(round(gx[i,j])))
        flow,fd=nx.maximum_flow(G,source,sink);assert abs(flow-raw_missing)<=TOL
        for i,j in np.ndindex(c.shape):gx[i,j]+=fd[('w',i)][('m',j)]-fd[('m',j)][('w',i)]
        gt+=time.perf_counter()-start;repaired=True
    gv=float(np.sum(gx*c));insist(independent(gx,s,d,u,c,gv));assert gv>=r.fun-TOL
    # Integer LP/MILP comparison (network integrality for integer data).
    print_case('extra integer transportation');S,D,_=model(s,d,u);mr,mt=mip(c.ravel(),S,s,D,d,u.ravel(),np.ones(n*m));require(mr);mx=mr.x.reshape(c.shape);iv=independent(mx,s,d,u,c,mr.fun);insist(iv);assert excess(abs(mx-np.round(mx)))<=TOL and abs(mr.fun-r.fun)<=TOL;checks['integer']=iv
    csv_out(OUT/'solution.csv',plans);csv_out(OUT/'scenarios.csv',rows);csv_out(OUT/'arc_prices.csv',[{'warehouse':data['warehouses'][i],'store':data['stores'][j],'capacity':u[i,j],'flow':x[i,j],'shadow_price':gamma[i,j],'cost':c[i,j],'reduced_cost':reduced[i,j]} for i,j in np.ndindex(c.shape)]);csv_out(OUT/'heuristic.csv',[{'warehouse':data['warehouses'][i],'store':data['stores'][j],'greedy_raw':raw[i,j],'greedy_final':gx[i,j],'optimal':x[i,j]} for i,j in np.ndindex(c.shape)])
    dump(OUT/'verification.json',checks);dump(OUT/'details.json',{'cases':records,'busiest':busiest,'congested':congest,'greedy':{'cost':gv,'gap_percent':100*(gv/r.fun-1),'seconds':gt,'raw_missing':raw_missing,'repaired':repaired,'x':gx},'integer':{'solver':stats(mr,mt),'x':mx},'dual_value':dualval})
    # Draw separate source fans: the same store label denotes the same network vertex.
    # This avoids overlapping edge labels while retaining all positive arcs and capacities.
    plot_setup();fig,axes=plt.subplots(2,2,figsize=(10,5.0))
    for i,ax in enumerate(axes.flat):
        ax.set_xlim(0,1);ax.set_ylim(-.12,1.12);ax.axis('off');ax.set_title(f'{data["warehouses"][i]}: запас {s[i]:g}, отгрузка {x[i].sum():g}',loc='left',fontsize=10,pad=2)
        js=[j for j in range(m) if x[i,j]>TOL];ys=np.linspace(.1,.9,len(js)) if len(js)>1 else [.5]
        ax.text(.10,.5,data['warehouses'][i],ha='center',va='center',bbox=dict(boxstyle='round,pad=.35',fc='#dbeafe',ec='#345b79'),fontsize=10,zorder=4)
        for j,yj in zip(js,ys):
            ax.annotate('',xy=(.82,yj),xytext=(.18,.5),arrowprops=dict(arrowstyle='->',color='#627b91',lw=.8+x[i,j]/11,shrinkA=2,shrinkB=3),zorder=1)
            # Label near destination; each has its own vertical lane.
            yp=.5+.76*(yj-.5);ax.text(.66,yp,f'{x[i,j]:g}/{u[i,j]:g}',fontsize=10,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=.6),zorder=3)
            ax.text(.90,yj,data['stores'][j],ha='center',va='center',bbox=dict(boxstyle='round,pad=.27',fc='#edf3f7',ec='#7b9aaf'),fontsize=10,zorder=4)
    fig.suptitle('Перевозки по складам: фактический поток / пропускная способность',fontsize=11);savefig(OUT/'network.png')
    fig,ax=plt.subplots(figsize=(7,3.8));im=ax.imshow(x/u,cmap='Blues',vmin=0,vmax=1);ax.set_xticks(range(m),data['stores']);ax.set_yticks(range(n),data['warehouses']);
    for i,j in np.ndindex(c.shape):ax.text(j,i,f'{x[i,j]:g}/{u[i,j]:g}',ha='center',va='center',color='white' if x[i,j]/u[i,j]>.6 else 'black')
    fig.colorbar(im,ax=ax,label='Доля загрузки');savefig(OUT/'utilization.png');print('PASS lab2',flush=True)
if __name__=='__main__':main()
