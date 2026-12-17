"""Resumable experiment runner built on the team's own functions (Persons 2-7)."""
import json,random,time,pickle,sys,os,copy
import numpy as np, torch, torch.nn as nn, gymnasium as gym
import matplotlib; matplotlib.use("Agg")
import team_p5 as T
from person6_validation import validate_agent
torch.set_num_threads(1)
# Person 7's cells (buffer, Double-DQN train_batch, save/load, plots, GIF), loaded unchanged
import types; _m=types.ModuleType("p7"); sys.modules["p7"]=_m; P7=_m.__dict__
nb=json.load(open("p7.ipynb"))
exec("import os,copy,json,random\nfrom pathlib import Path\nimport numpy as np,torch,torch.nn as nn,gymnasium as gym,matplotlib.pyplot as plt\nENV_NAME='CartPole-v1'\ndevice=torch.device('cpu')\nOUT_DIR=Path('figs');OUT_DIR.mkdir(exist_ok=True)",P7)
for i in (6,8,10,12,16,18,20): exec(''.join(nb['cells'][i]['source']),P7)

BASE=dict(hidden=(128,128),lr=1e-3,cap=10000,batch=64,eps_decay=0.995,eps_min=0.01,warmup=1000,target=10,episodes=200,seed=42,val_every=25,val_eps=5,clip=0,p7=False,tau=0)

def clipped_batch(pn,tn,buf,opt,batch_size,gamma,max_norm):   # Person 4's update + clipping (PDF Task 3.1)
    s,a,r,ns,d=[torch.as_tensor(x) for x in buf.sample(batch_size)]
    q=pn(s).gather(1,a.long().unsqueeze(1)).squeeze(1)
    with torch.no_grad(): y=r+gamma*tn(ns).max(1).values*(1-d)
    loss=nn.SmoothL1Loss()(q,y); opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(pn.parameters(),max_norm); opt.step(); return float(loss.item())

def run(name,c,deadline):
    sp=f"state/{name}.pkl"
    if os.path.exists(sp):
        S=pickle.load(open(sp,"rb")); random.setstate(S['py']); np.random.set_state(S['np']); torch.set_rng_state(S['th'])
    else:
        random.seed(c['seed']); np.random.seed(c['seed']); torch.manual_seed(c['seed'])
        Net=P7['DQN'] if c['p7'] else T.DQN
        pn=Net(4,2,c['hidden']); tn=Net(4,2,c['hidden']); tn.load_state_dict(pn.state_dict())
        S=dict(pn=pn,tn=tn,opt=torch.optim.Adam(pn.parameters(),lr=c['lr']),
               buf=(P7['ReplayBuffer'] if c['p7'] else T.ReplayBuffer)(c['cap']),env=gym.make('CartPole-v1'),
               eps=1.0,ep=0,train=[],loss=[],val=[],best=-1,best_sd=None,best_ep=0,solved=0,secs=0.0)
    pn,tn,opt,buf,env=S['pn'],S['tn'],S['opt'],S['buf'],S['env']
    def save():
        S.update(py=random.getstate(),np=np.random.get_state(),th=torch.get_rng_state()); pickle.dump(S,open(sp,"wb"))
    t0=time.time()
    while S['ep']<c['episodes'] and not (c['p7'] and S['solved']>=3):
        if time.time()>deadline: S['secs']+=time.time()-t0; save(); return False
        ep=S['ep']+1
        st,_=env.reset(seed=c['seed'] if ep==1 else None)
        R=0;L=[];done=False
        while not done:
            a=T.select_action(pn,st,S['eps'],2,'cpu')
            ns,r,term,trunc,_=env.step(a); done=term or trunc
            buf.push(st,a,r,ns,term); st=ns; R+=r
            if len(buf)>=max(c['batch'],c['warmup']):
                if c['p7']:
                    L.append(P7['train_batch'](pn,tn,buf,opt,c['batch'],0.99,'cpu'))
                    with torch.no_grad():
                        for tp,p in zip(tn.parameters(),pn.parameters()): tp.lerp_(p,c['tau'])
                elif c['clip']: L.append(clipped_batch(pn,tn,buf,opt,c['batch'],0.99,c['clip']))
                else: L.append(T.train_batch(pn,tn,buf,opt,c['batch'],0.99,'cpu'))
        S['ep']=ep; S['train'].append(R); S['loss'].append(float(np.mean(L)) if L else None)
        S['eps']=T.decay_epsilon(S['eps'],c['eps_min'],c['eps_decay'])
        if not c['p7'] and ep%c['target']==0: tn.load_state_dict(pn.state_dict())
        if ep%c['val_every']==0:
            ve=gym.make('CartPole-v1'); v=validate_agent(ve,pn,episodes=c['val_eps'],seed=20001); ve.close()
            S['val'].append((ep,v))
            if v>=S['best']: S['best'],S['best_ep'],S['best_sd']=v,ep,copy.deepcopy(pn.state_dict())
            S['solved']=S['solved']+1 if v>=475 else 0
    S['secs']+=time.time()-t0
    te=gym.make('CartPole-v1')
    final=validate_agent(te,pn,episodes=20,seed=10001,return_rewards=True)
    torch.save(pn.state_dict(),f"res/{name}_last.pth")
    torch.save(S['best_sd'],f"res/{name}_best.pth")
    pn.load_state_dict(S['best_sd']); best=validate_agent(te,pn,episodes=20,seed=10001,return_rewards=True)
    json.dump(dict(cfg=c,train=S['train'],loss=S['loss'],val=S['val'],best_ep=S['best_ep'],final_test=final,best_test=best,secs=S['secs']),open(f"res/{name}.json","w"))
    if os.path.exists(sp): os.remove(sp)
    return True

def jobs():
    J={}
    def add(n,**k):
        for s in (42,43,44): J[f"{n}_s{s}"]={**BASE,**k,'seed':s}
    for lr in (1e-2,1e-3,1e-4):
        for h in (64,128,256): add(f"sweep_lr{lr:g}_h{h}",hidden=(h,h),lr=lr)
    for cap in (1000,50000): add(f"buf{cap}",cap=cap)
    add("arch_deep",hidden=(256,128,64)); add("arch_wide",hidden=(512,))
    for d in (0.98,0.99): add(f"eps{d}",eps_decay=d)
    add("clip1",clip=1.0)
    add("team500",episodes=500,val_every=50)          # Person 5 exactly as submitted
    J["p7_s42"]={**BASE,'p7':True,'episodes':1500,'cap':50000,'batch':128,'lr':5e-4,'eps_min':0.02,'tau':0.005,'val_every':20,'val_eps':10,'seed':42}
    for s in (43,44): J[f"p7_s{s}"]={**J["p7_s42"],'seed':s}
    return J

if __name__=="__main__":
    deadline=time.time()+285; J=jobs()
    order=sorted(J,key=lambda n:(0 if n=="team500_s42" else 4 if n.startswith("p7") else 2 if n.endswith("s42") else 3, n))
    for n in order:
        if os.path.exists(f"res/{n}.json"): continue
        if time.time()>deadline or not run(n,J[n],deadline): break
        d=json.load(open(f"res/{n}.json")); print(n,d['train'].__len__(),round(np.mean(d['final_test']),1),round(np.mean(d['best_test']),1),round(d['secs']),flush=True)
    print("done",sum(os.path.exists(f"res/{n}.json") for n in J),"/",len(J))
