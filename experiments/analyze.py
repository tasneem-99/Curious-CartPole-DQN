import json,glob,re,numpy as np,torch,gymnasium as gym,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, os
from PIL import Image
import team_p5 as T
os.makedirs("figs",exist_ok=True)
R={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob("res/*.json")}
G={}
for n,d in R.items(): G.setdefault(n.rsplit("_s",1)[0],{})[int(n.rsplit("_s",1)[1])]=d
rows=[]
for g,v in sorted(G.items()):
    ds=[v[s] for s in sorted(v)]
    last=[np.mean(d['final_test']) for d in ds]; best=[np.mean(d['best_test']) for d in ds]
    bv=[max(x for _,x in d['val']) for d in ds]; ft=[np.mean(d['train'][-20:]) for d in ds]
    conv=[next((i+1 for i,x in enumerate(d['train']) if x>195),None) for d in ds]
    m100=[next((i+1 for i in range(99,len(d['train'])) if np.mean(d['train'][i-99:i+1])>=195),None) for d in ds]
    rows.append(dict(config=g,best_val=np.mean(bv),final_train=np.mean(ft),last=np.mean(last),last_sd=np.std(last),best=np.mean(best),best_sd=np.std(best),
        last_seeds=[round(float(x),1) for x in last],best_seeds=[round(float(x),1) for x in best],first_over_195=conv,avg100_195=m100,eps=[len(d['train']) for d in ds],best_ep=[d['best_ep'] for d in ds]))
    print(g,"bv=%.0f ft=%.0f last=%.0f±%.0f best=%.0f±%.0f"%(rows[-1]['best_val'],rows[-1]['final_train'],rows[-1]['last'],rows[-1]['last_sd'],rows[-1]['best'],rows[-1]['best_sd']),rows[-1]['last_seeds'],rows[-1]['best_seeds'],conv,m100)
json.dump(rows,open("figs/results_summary.json","w"),indent=1)
import csv
w=csv.DictWriter(open("figs/results_summary.csv","w"),fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
env=gym.make('CartPole-v1'); env.action_space.seed(0); rnd=[]
for i in range(100):
    env.reset(seed=i); n=0; done=False
    while not done: _,r,a,b,_=env.step(env.action_space.sample()); n+=r; done=a or b
    rnd.append(n)
print("random",np.mean(rnd),np.std(rnd),min(rnd),max(rnd))
ma=lambda x,w=20:np.convolve(x,np.ones(w)/w,'valid')
# learning curves
fig,ax=plt.subplots(2,2,figsize=(12,8))
for g,lab,c in (("team500","Team baseline","tab:blue"),("p7","Improved","tab:orange")):
    for s,d in sorted(G[g].items()):
        l=lab if s==42 else None
        ax[0,0].plot(d['train'],alpha=.3,color=c,lw=.7,label=l); ax[0,1].plot(range(19,len(d['train'])),ma(d['train']),color=c,label=l)
        ax[1,0].plot(*zip(*d['val']),color=c,alpha=.7,label=l); ax[1,1].plot([x if x is not None else np.nan for x in d['loss']],color=c,alpha=.5,label=l)
for a,t,y in zip(ax.flat,("Training reward","Moving average (20 episodes)","Greedy validation reward","Mean loss per episode"),("Reward","Reward","Reward","Huber loss")):
    a.set_title(t); a.set_xlabel("Episode"); a.set_ylabel(y); a.legend(fontsize=8)
ax[1,0].axhline(195,ls='--',c='r'); ax[1,1].set_yscale('log')
plt.tight_layout(); plt.savefig("figs/learning_curves.png",dpi=130); plt.close()
# sweep + architecture + buffer + exploration
def bar(a,names,labels,title):
    x=np.arange(len(names)); by={r['config']:r for r in rows}
    for k,off,lab in (('last',-.2,'Last weights'),('best',.2,'Best validation checkpoint')):
        a.bar(x+off,[by[n][k] for n in names],.4,label=lab)
        for i,n in enumerate(names): a.plot([i+off]*3,by[n][k+'_seeds'],'k.',ms=5)
    a.set_xticks(x,labels); a.set_title(title); a.set_ylim(0,520); a.axhline(195,ls='--',c='r')
fig,ax=plt.subplots(2,2,figsize=(12,8))
bar(ax[0,0],["sweep_lr0.001_h128","arch_deep","arch_wide"],["Shallow 128-128","Deep 256-128-64","Wide 512"],"Architecture")
bar(ax[0,1],["buf1000","sweep_lr0.001_h128","buf50000"],["1k","10k","50k"],"Replay buffer size")
bar(ax[1,0],["eps0.98","eps0.99","sweep_lr0.001_h128"],["0.98","0.99","0.995"],"Epsilon decay per episode")
bar(ax[1,1],["sweep_lr0.001_h128","clip1"],["No clipping","Clip norm 1.0"],"Gradient clipping")
ax[0,0].legend(fontsize=8); plt.tight_layout(); plt.savefig("figs/comparisons.png",dpi=130); plt.close()
by={r['config']:r for r in rows}
fig,ax=plt.subplots(1,2,figsize=(12,4.5))
for a,k,t in ((ax[0],'last','Last weights'),(ax[1],'best','Best validation checkpoint')):
    M=np.array([[by[f"sweep_lr{l}_h{h}"][k] for h in (64,128,256)] for l in ("0.01","0.001","0.0001")])
    im=a.imshow(M,vmin=0,vmax=500); a.set_xticks(range(3),(64,128,256)); a.set_yticks(range(3),(0.01,0.001,0.0001)); a.set_xlabel("Hidden units"); a.set_ylabel("Learning rate"); a.set_title(t)
    for i in range(3):
        for j in range(3): a.text(j,i,f"{M[i,j]:.0f}",ha='center',va='center',color='w' if M[i,j]<300 else 'k')
    fig.colorbar(im,ax=a)
plt.tight_layout(); plt.savefig("figs/sweep_heatmap.png",dpi=130); plt.close()
# policy
def load(p,Net=T.DQN):
    m=Net(4,2,(128,128)); m.load_state_dict(torch.load(p,weights_only=True)); m.eval(); return m
pos=np.linspace(-2.4,2.4,100); ang=np.linspace(-.2095,.2095,100); P,A=np.meshgrid(pos,ang)
fig,ax=plt.subplots(2,2,figsize=(12,8))
for i,(p,t) in enumerate((("res/team500_s42_last.pth","Team baseline"),("res/p7_s42_best.pth","Improved agent"))):
    m=load(p)
    for j,(vel,lab) in enumerate(((0,"angular velocity = 0"),(0.5,"angular velocity = +0.5"))):
        S=np.stack([P,0*P,A,0*P+vel],-1).reshape(-1,4).astype(np.float32)
        with torch.no_grad(): act=m(torch.from_numpy(S)).argmax(1).numpy().reshape(P.shape)
        a=ax[i,j]; a.imshow(act,origin='lower',extent=[-2.4,2.4,-.2095,.2095],aspect='auto',cmap='coolwarm',vmin=0,vmax=1)
        a.set_title(f"{t}, {lab}"); a.set_xlabel("Cart position"); a.set_ylabel("Pole angle (rad)")
        print(t,lab,"frac right",act.mean(),"agree sign(angle)",(act==(A>0)).mean())
fig.suptitle("Greedy action: blue = push left, red = push right (cart velocity = 0)"); plt.tight_layout(); plt.savefig("figs/policy.png",dpi=130); plt.close()
# gif
m=load("res/p7_s42_best.pth"); e=gym.make('CartPole-v1',render_mode='rgb_array'); s,_=e.reset(seed=10001); F=[];n=0;done=False
while not done:
    if n%3==0: F.append(Image.fromarray(e.render()).resize((450,300)))
    with torch.no_grad(): a=int(m(torch.tensor(s,dtype=torch.float32)).argmax())
    s,r,x,y,_=e.step(a); n+=1; done=x or y
F[0].save("figs/trained_agent.gif",save_all=True,append_images=F[1:],duration=60,loop=0); print("gif steps",n)
