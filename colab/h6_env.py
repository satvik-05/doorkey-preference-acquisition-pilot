"""Native MiniGrid dynamics; compact observations and simulator-checkable action classes."""
from collections import deque
from functools import lru_cache
import copy
import gymnasium as gym
import minigrid
import numpy as np

ENV = "MiniGrid-DoorKey-6x6-v0"
if ENV not in gym.registry:
    minigrid.register_minigrid_envs()
H = 360
DIR = ((1,0),(0,1),(-1,0),(0,-1))
GOAL = (4,4)
def new_env():
    e = gym.make(ENV).unwrapped
    assert e.max_steps == H and e.action_space.n == 7
    return e

def objects(e):
    door = next(o for o in e.grid.grid if o is not None and o.type=="door")
    key = next((o for o in e.grid.grid if o is not None and o.type=="key"),None)
    return door,key

def state(e,door,key):
    x,y=map(int,e.agent_pos); dx,dy=map(int,door.cur_pos)
    carry=int(e.carrying is not None)
    kx,ky=(-1,-1) if carry else map(int,key.cur_pos)
    # The door's x also specifies the entire vertical partition. No hidden geometry.
    return (x,y,int(e.agent_dir),dx,dy,int(door.is_open),int(door.is_locked),kx,ky,carry,int(e.step_count))

def reset(e,seed):
    e.reset(seed=int(seed)); d,k=objects(e);return d,k

def banks(nseed,smoke):
    sizes=[16,12,4,4]+[4]*nseed if smoke else [160,100,32,32]+[100]*nseed
    e=new_env(); seen=set(); vals=[]; i=10000
    while len(vals)<sum(sizes):
        d,k=reset(e,i); fp=state(e,d,k)[:-1]
        if fp not in seen: seen.add(fp); vals.append(i)
        i+=1
        if i>200000: raise RuntimeError("Insufficient unique initial configurations")
    e.close(); vals=np.random.default_rng(701).permutation(vals)
    return [v.tolist() for v in np.split(vals,np.cumsum(sizes)[:-1])]

def encode(s):
    v=np.asarray(s,dtype=np.float32).reshape(-1,11).copy()
    orient=np.eye(4,dtype=np.float32)[v[:,2].astype(int)]
    v[:,[0,1,3,4,7,8]]/=5; v[:,10]/=H
    return np.concatenate((v[:,[0,1,3,4,5,6,7,8,9,10]],orient),axis=1)

def cell(x,y,s):
    _,_,_,dx,dy,op,_,kx,ky,_,_=s
    if (x,y)==(dx,dy):return "open" if op else "door"
    if x<=0 or y<=0 or x>=5 or y>=5 or x==dx:return "wall"
    if (x,y)==(kx,ky):return "key"
    return "goal" if (x,y)==GOAL else "empty"

def classes(s):
    x,y,o,dx,dy,op,locked,kx,ky,carry,t=s
    vx,vy=DIR[o]; c=cell(x+vx,y+vy,s)
    effective=[True,True,c in ("empty","open","goal"),c=="key" and not carry,
               c=="empty" and bool(carry),c in ("door","open") and (not locked or carry),False]
    return np.array([i if eff else 6 for i,eff in enumerate(effective)],np.int8)

def check_classes(e,d,k):
    s=state(e,d,k); pred=classes(s); outcomes=[]
    for a in range(7):
        clone,cd,ck=copy.deepcopy((e,d,k)); _,r,end,cut,_=clone.step(a)
        outcomes.append((state(clone,cd,ck),r,end,cut))
    for i in range(7):
        for j in range(7): assert (pred[i]==pred[j])==(outcomes[i]==outcomes[j]),(s,i,j)
    assert s==state(e,d,k)

@lru_cache(maxsize=20000)
def route(core):
    s=(*core,0); x,y,o,dx,dy,op,locked,kx,ky,carry,t=s
    # Navigate to the key, unlock/open the door, or enter the goal.
    target,interaction=((kx,ky),3) if locked and not carry else (((dx,dy),5) if not op else (GOAL,2))
    queue=deque([(x,y,o,None)]); seen={(x,y,o)}
    while queue:
        x,y,o,first=queue.popleft(); vx,vy=DIR[o]; nx,ny=x+vx,y+vy
        if (nx,ny)==target:return interaction if first is None else first
        options=[(0,x,y,(o-1)%4),(1,x,y,(o+1)%4)]
        if cell(nx,ny,s) in ("empty","open","goal"):options.append((2,nx,ny,o))
        for a,xx,yy,oo in options:
            if (xx,yy,oo) not in seen:
                seen.add((xx,yy,oo));queue.append((xx,yy,oo,a if first is None else first))
    return 0

def controller(s,kind,rng):
    a=route(s[:-1]); walk,key,door,freeze=CONTROLLERS[kind]
    u,v,w=rng.random(3)
    if u<freeze:return 6
    if v<(key if a==3 else door if a==5 else walk):return int(w*7)
    return a

CONTROLLERS=[(.04,.85,.02,.0),(.04,.02,.85,.0),(.18,.04,.04,.0),
             (.05,.12,.12,.30),(.65,.35,.35,.05),(.95,.95,.95,.0),
             (.05,1.,.05,.10),(.05,.05,1.,.10)]

def feature_sum(states):
    # Includes legitimate and distracting physical transition features. No action names or rewards.
    v=np.asarray(states); a,b=v[:-1],v[1:]; n=len(a)
    goal=(b[:,0]==4)&(b[:,1]==4); moved=(a[:,:2]!=b[:,:2]).any(1)
    return np.array([n/100,goal.sum(),(goal*b[:,10]/H).sum(),
        (b[:,9]>a[:,9]).sum(),(b[:,9]<a[:,9]).sum(),(b[:,5]>a[:,5]).sum(),
        (b[:,6]<a[:,6]).sum(),moved.sum()/100,(a[:,2]!=b[:,2]).sum()/100,
        (b[:,0]==b[:,3]).sum()/100,b[:,9].sum()/100,(~moved).sum()/100],float)
