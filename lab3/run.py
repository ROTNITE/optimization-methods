"""Capacitated facility-location MILP and LP relaxation, independently verified."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import networkx as nx
HERE=Path(__file__).resolve().parent; OUT=HERE/'results'; OUT.mkdir(exist_ok=True)
def model(f,c,u,d,mult=1,strong=False):
    n,m=c.shape; N=n+n*m; obj=np.r_[f,c.ravel()]; A=[]; b=[]; E=[]
    for i in range(n):
        a=np.zeros(N);a[n+i*m:n+(i+1)*m]=1;A.append(a.copy());b.append(u[i]);a[i]=-mult*u[i];A.append(a);b.append(0)
        if strong:
            for j in range(m):
                a=np.zeros(N);a[n+i*m+j]=1;a[i]=-min(u[i],d[j]);A.append(a);b.append(0)
    for j in range(m):
        a=np.zeros(N);a[n+j::m]=1;E.append(a)
    return obj,np.array(A),np.array(b),np.array(E),np.r_[np.where(u>0,1,0),np.minimum(u[:,None],d[None,:]).ravel()]
def solve(f,c,u,d,mult=1,strong=False,integer=False,limit=60):
    obj,A,b,E,upper=model(f,c,u,d,mult,strong);n=len(f)
    if integer:
        mat=np.vstack([A,E]);lower=np.r_[np.full(len(b),-np.inf),d];hi=np.r_[b,d]
        return timed(milp,obj,integrality=np.r_[np.ones(n),np.zeros(len(obj)-n)],bounds=Bounds(np.zeros(len(obj)),upper),constraints=LinearConstraint(mat,lower,hi),options={'disp':True,'presolve':True,'mip_rel_gap':0.0,'time_limit':limit})
    return lp(obj,A,b,E,d,list(zip(np.zeros(len(obj)),upper)))
def verify(f,c,u,d,y,x,value,integer,mult=1,strong=False):
    checks={'nonnegative':excess(-np.r_[y,x.ravel()]),'y_upper':excess(y-np.where(u>0,1,0)),'physical_capacity':excess(x.sum(1)-u),'demand_balance':excess(abs(x.sum(0)-d)),'big_M':excess(x.sum(1)-mult*u*y),'arc_upper':excess(x-np.minimum(u[:,None],d[None,:]))}
    if strong:checks['strengthened_links']=excess(x-np.minimum(u[:,None],d[None,:])*y[:,None])
    if integer:checks.update(integrality=excess(abs(y-np.round(y))),true_capacity_link=excess(x.sum(1)-u*y))
    return verify_checks(checks,f@y+np.sum(c*x),value)
def extract(r,t,f,c,u,d,integer,mult=1,strong=False):
    if r.x is None:return {'solver':stats(r,t),'objective':None},None
    n=len(f);y=r.x[:n];x=r.x[n:].reshape(c.shape);v=verify(f,c,u,d,y,x,r.fun,integer,mult,strong);insist(v)
    return {'solver':stats(r,t),'objective':r.fun,'y':y,'x':x,'fixed_cost':f@y,'transport_cost':np.sum(c*x)},v

def enumerate_open(f,c,u,d):
    n,m=c.shape;best=float('inf');count=0;bestset=[]
    for mask in range(1<<n):
        ids=[i for i in range(n) if mask>>i&1]
        if sum(u[i] for i in ids)<sum(d) or any(u[i]==0 for i in ids):continue
        count+=1;G=nx.DiGraph();G.add_node('s',demand=-int(sum(d)))
        for j in range(m):G.add_node(('c',j),demand=int(d[j]))
        for i in ids:
            G.add_edge('s',('w',i),capacity=int(u[i]),weight=0)
            for j in range(m):G.add_edge(('w',i),('c',j),capacity=int(d[j]),weight=int(c[i,j]))
        val=sum(f[i] for i in ids)+nx.min_cost_flow_cost(G)
        if val<best:best=val;bestset=[ids]
        elif val==best:bestset.append(ids)
    return {'checked_masks':1<<n,'feasible_masks':count,'minimum':best,'optimal_sets':bestset}
def greedy(f,c,u,d):
    n,m=c.shape;rem=d.copy();y=np.zeros(n);x=np.zeros_like(c,dtype=float)
    # At each step choose warehouse minimizing cost per unit for its cheapest reachable residual demand.
    while sum(rem)>TOL:
        candidates=[]
        for i in range(n):
            if y[i] or u[i]<=0:continue
            alloc=np.zeros(m);left=u[i]
            for j in sorted(range(m),key=lambda j:(c[i,j],j)):
                v=min(left,rem[j]);alloc[j]=v;left-=v
            if sum(alloc)>TOL:candidates.append(((f[i]+c[i]@alloc)/sum(alloc),i,alloc))
        if not candidates:raise ValueError('infeasible greedy residual')
        _,i,alloc=min(candidates,key=lambda a:(a[0],a[1]));y[i]=1;x[i]=alloc;rem-=alloc
    return y,x

def main():
    data=load(HERE/'data.json');f,c,u,d=[np.array(data[k],float) for k in ['fixed','cost','capacity','demand']];n,m=c.shape
    def scenario(name,uu,dd):
        print_case(name+' LP');lr,lt=solve(f,c,uu,dd);require(lr);L,lv=extract(lr,lt,f,c,uu,dd,False)
        print_case(name+' MILP');ir,it=solve(f,c,uu,dd,integer=True);require(ir);I,iv=extract(ir,it,f,c,uu,dd,True)
        en=enumerate_open(f,c,uu,dd);assert abs(en['minimum']-I['objective'])<=TOL and L['objective']<=I['objective']+TOL
        return {'capacity':uu,'demand':dd,'lp':L,'milp':I,'gap_pct':100*(I['objective']-L['objective'])/I['objective']},{'lp':lv,'milp':iv,'enumeration':en}
    deficit=np.floor(.8*u);stress=deficit.copy();stress[np.argmax(u)]=0;growth=np.ceil(1.2*d)
    cases={};checks={};rows=[];plans=[];opens=[]
    for name,uu,dd in [('base',u,d),('deficit',deficit,d),('stress',stress,growth)]:
        rec,v=scenario(name,uu,dd);cases[name]=rec;checks[name]=v;I=rec['milp'];L=rec['lp'];rows.append({'scenario':name,'capacity_total':sum(uu),'demand_total':sum(dd),'lp_objective':L['objective'],'milp_objective':I['objective'],'gap_pct':rec['gap_pct'],'branch_gap':I['solver']['mip_gap'],'status':I['solver']['status'],'open':';'.join(data['warehouse_names'][i] for i in range(n) if I['y'][i]>.5)})
        for typ,result in [('lp',L),('milp',I)]:
            for i in range(n):
                opens.append({'scenario':name,'formulation':typ,'warehouse':data['warehouse_names'][i],'y':result['y'][i],'load':sum(result['x'][i]),'capacity':uu[i]})
                for j in range(m):plans.append({'scenario':name,'formulation':typ,'warehouse':data['warehouse_names'][i],'client':data['client_names'][j],'flow':result['x'][i,j],'tariff':c[i,j]})
    I=cases['base']['milp']; (gy,gx),gt=timed(greedy,f,c,u,d);gv=f@gy+np.sum(c*gx);gcheck=verify(f,c,u,d,gy,gx,gv,True);insist(gcheck);checks['greedy']=gcheck;assert gv>=I['objective']-TOL
    comp=[{'method':'MILP','objective':I['objective'],'gap_pct':0,'seconds':I['solver']['seconds']},{'method':'Greedy','objective':gv,'gap_pct':100*(gv/I['objective']-1),'seconds':gt}]
    big=[]; formulations={}
    for mult,strong,label in [(1,False,'M=U'),(10,False,'M=10U'),(1000,False,'M=1000U'),(1,True,'M=U + arc links')]:
        print_case('formulation '+label+' LP');r,t=solve(f,c,u,d,mult,strong);require(r);L,lv=extract(r,t,f,c,u,d,False,mult,strong)
        print_case('formulation '+label+' MILP');r,t=solve(f,c,u,d,mult,strong,True);require(r);R,rv=extract(r,t,f,c,u,d,True,mult,strong);assert abs(R['objective']-I['objective'])<=TOL;checks[label]={'lp':lv,'milp':rv};formulations[label]={'multiplier':mult,'strong':strong,'lp':L,'milp':R};big.append({'formulation':label,'lp_objective':L['objective'],'milp_objective':R['objective'],'gap_pct':100*(R['objective']-L['objective'])/R['objective'],'nodes':R['solver']['nodes'],'milp_seconds':t,'branch_gap':R['solver']['mip_gap']})
    assert big[2]['lp_objective']<=big[1]['lp_objective']+TOL<=big[0]['lp_objective']+2*TOL and big[3]['lp_objective']>=big[0]['lp_objective']-TOL
    scale=[]; scale_details={}; scale_runs=[]
    for size in [6,12,24,36]:
        q=load(HERE/f'data_scale_{size}.json');ff,cc,uu,dd=[np.array(q[k],float) for k in ['fixed','cost','capacity','demand']];print_case(f'scale {size} LP');r,t=solve(ff,cc,uu,dd,1,True);require(r);L,lv=extract(r,t,ff,cc,uu,dd,False,1,True)
        runs=[];checks[f'scale_{size}_lp']=lv
        for k in range(3):
            print_case(f'scale {size} MILP repeat {k+1}');r,t=solve(ff,cc,uu,dd,1,True,True,limit=3);R,rv=extract(r,t,ff,cc,uu,dd,True,1,True);assert r.status in (0,1);runs.append(R);checks[f'scale_{size}_{k}']=rv;scale_runs.append({'warehouses':size,'repeat':k+1,'status':R['solver']['status'],'objective':R['objective'],'dual_bound':R['solver']['dual_bound'],'mip_gap':R['solver']['mip_gap'],'nodes':R['solver']['nodes'],'seconds':R['solver']['seconds']})
        scale_details[str(size)]={'lp':L,'runs':runs}
        valid=[r for r in runs if r['objective'] is not None];best=min(valid,key=lambda r:r['objective']) if valid else None;scale.append({'warehouses':size,'clients':q['m'],'variables':size*(q['m']+1),'lp_objective':L['objective'],'milp_incumbent':None if best is None else best['objective'],'lp_gap_pct':None if best is None else 100*(best['objective']-L['objective'])/best['objective'],'median_seconds':float(np.median([r['solver']['seconds'] for r in runs])),'branch_gap_max':max((r['solver']['mip_gap'] for r in valid if r['solver']['mip_gap'] is not None),default=None),'statuses':';'.join(r['solver']['status'] for r in runs),'nodes':';'.join(str(r['solver']['nodes']) for r in runs)})
    csv_out(OUT/'solution.csv',plans);csv_out(OUT/'opening.csv',opens);csv_out(OUT/'scenarios.csv',rows);csv_out(OUT/'method_comparison.csv',comp);csv_out(OUT/'big_m.csv',big);csv_out(OUT/'scaling.csv',scale);csv_out(OUT/'scaling_runs.csv',scale_runs);dump(OUT/'extended_plans.json',{'formulations':formulations,'scaling':scale_details});dump(OUT/'verification.json',checks);dump(OUT/'details.json',{'cases':cases,'greedy':{'y':gy,'x':gx,'cost':gv,'seconds':gt},'big_m':big,'scaling':scale})
    plot_setup();fig,ax=plt.subplots(figsize=(7,4.2));xy=np.array(data['warehouse_xy']);cl=np.array(data['client_xy']);active=np.array(I['y'])>.5;X=np.array(I['x']);
    for i,j in np.ndindex(c.shape):
        if X[i,j]>TOL:ax.plot([xy[i,0],cl[j,0]],[xy[i,1],cl[j,1]],color='#7890a0',alpha=.6,linewidth=.7+X[i,j]/4,zorder=1)
    ax.scatter(*xy[active].T,marker='s',s=90,label='Открытый склад',color='#14558c');ax.scatter(*xy[~active].T,marker='s',s=75,label='Закрытый кандидат',facecolors='none',edgecolors='#777');ax.scatter(*cl.T,marker='o',label='Клиент',color='#d67427')
    for pts,names in [(xy,data['warehouse_names']),(cl,data['client_names'])]:
        for (a,b),name in zip(pts,names):ax.annotate(name,(a,b),xytext=(4,4),textcoords='offset points')
    ax.set_xlabel('Координата X');ax.set_ylabel('Координата Y');ax.legend(fontsize=8,loc='best');savefig(OUT/'facility_map.png')
    fig,ax=plt.subplots(figsize=(7,3.8));xx=np.arange(n);w=.25
    for k,(name,rec) in enumerate(cases.items()):ax.bar(xx+(k-1)*w,rec['milp']['y'],w,label=['База','Дефицит','Стресс'][k]);
    ax.set_xticks(xx,data['warehouse_names']);ax.set_yticks([0,1]);ax.set_ylabel('Открыт (1/0)');ax.legend();savefig(OUT/'selected.png')
    fig,ax=plt.subplots(figsize=(7,3.6));ax.bar(range(len(big)),[a['lp_objective'] for a in big],label='LP-граница');ax.axhline(I['objective'],linestyle='--',label='MILP-оптимум');ax.set_xticks(range(len(big)),[a['formulation'] for a in big],rotation=12);ax.set_ylabel('Стоимость, у.е.');ax.legend();savefig(OUT/'big_m.png')
    fig,ax=plt.subplots(figsize=(7,3.6));ax.plot([a['warehouses'] for a in scale],[a['median_seconds'] for a in scale],marker='o');ax.set_yscale('log');ax.set_xlabel('Кандидатов');ax.set_ylabel('Медиана MILP, с');savefig(OUT/'scaling_time.png')
    fig,ax=plt.subplots(figsize=(7,3.6));ax.plot([a['warehouses'] for a in scale],[a['lp_gap_pct'] for a in scale],marker='o',label='LP–MILP (или incumbent)');ax.plot([a['warehouses'] for a in scale],[None if a['branch_gap_max'] is None else 100*a['branch_gap_max'] for a in scale],marker='s',label='Зазор ветвления');ax.set_xlabel('Кандидатов');ax.set_ylabel('Зазор, %');ax.legend();savefig(OUT/'scaling_gap.png');print('PASS lab3',flush=True)
if __name__=='__main__':main()
