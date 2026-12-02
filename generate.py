"""Deterministic synthetic input generation, separate from models."""
from common import *
N,Q,Y=22,0,26
V=1+(17*N+7*Q+Y)%20; SEED=10000+100*Q+N
META={'student':'Прасолов Василий Сергеевич','group':'Б24-507','N':N,'Q':Q,'Y':Y,'variant':V,'seed':SEED,'variant_confirmed':True}
def generate1():
    rng=np.random.default_rng(SEED)
    A=np.array([[4,3,7,5,2],[3,4,2,5,6],[5,4,6,3,2],[2,3,2,5,4]],float)
    profit=np.array([42,48,57,51,43])+rng.integers(-3,4,5)
    return {**META,'products':['Вал','Втулка','Шестерня','Фланец','Корпус'],'resources':['Токарный (ч)','Фрезерный (ч)','Шлифовальный (ч)','Сверлильный (ч)'],'A':A,'profit':profit,'resources_available':[160,150,155,100],'demand_cap':[25,28,20,22,25],'profit_unit':'тыс. руб. за партию','volume_unit':'условная партия','generation':'Нормы станко-часов, лимиты и спрос заданы вручную; маржа = опорная маржа [42,48,57,51,43] + целая поправка U[-3,3] из PCG64(seed).'}
def generate2():
    rng=np.random.default_rng(SEED)
    return {**META,'warehouses':[f'С{i+1}' for i in range(4)],'stores':[f'М{j+1}' for j in range(6)],'supply':[26,25,24,25],'demand':[16,13,18,12,17,14],'cost':rng.integers(3,19,(4,6)),'capacity':rng.integers(8,19,(4,6)),'generation':'PCG64(seed): тарифы U{3,...,18}, пропускные способности U{8,...,18}; запасы и потребности фиксированы. Единица потока — паллета за день, стоимость — у.е./паллету.'}
def generate3(n=6):
    rng=np.random.default_rng(SEED)
    m=round(n*4/3)
    xy=rng.integers(0,51,(n,2)); clients=rng.integers(0,51,(m,2))
    cap=rng.integers(27,43,n); dem=rng.integers(8,15,m); fixed=rng.integers(65,121,n)
    cost=1+np.ceil(np.linalg.norm(xy[:,None,:]-clients[None,:,:],axis=2)/6).astype(int)
    return {**META,'n':n,'m':m,'warehouse_names':[f'С{i+1}' for i in range(n)],'client_names':[f'К{j+1}' for j in range(m)],'warehouse_xy':xy,'client_xy':clients,'capacity':cap,'demand':dem,'fixed':fixed,'cost':cost,'generation':'PCG64(seed), координаты U{0,...,50}, ёмкости U{27,...,42}, спрос U{8,...,14}, фиксированная плата U{65,...,120}, тариф 1+ceil(евклидово расстояние/6). Масштабы генерируются отдельно с тем же seed.'}
if __name__=='__main__':
    for i,fun in enumerate([generate1,generate2,generate3],1):dump(ROOT/f'lab{i}'/'data.json',fun())
    for n in [6,12,24,36]:dump(ROOT/'lab3'/f'data_scale_{n}.json',generate3(n))
