"""Reconstruct effect and command terms from recorded state and actions in primary pool 0."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root/'colab'))
from h6_env import new_env, reset, check_classes, state, classes
pool = root/'results/doorkey_bottleneck/pool_00'
p, c = 1/4096, .999
scores, returns, residual, effect_diff = [], [], 0., 0.
frame = None
steps = 0
for shard in sorted(pool.glob('replay_*.npz')):
    with np.load(shard) as d:
        path, actions, logs = d['s'], d['a'], d['logs']
        s0 = a0 = 0
        for size, layout, utility in zip(d['length'], d['layout'], d['utility']):
            s = path[s0:s0+size]
            a = actions[a0:a0+size]
            lp = logs[a0:a0+size]
            front = s[:,:2] + np.array([[1,0],[0,1],[-1,0],[0,-1]])[s[:,2]]
            key = (front==s[:,7:9]).all(1) & (s[:,9]==0) & (s[:,6]==1)
            door = (front==s[:,3:5]).all(1) & (s[:,9]==1) & (s[:,6]==1)
            effects = []
            for arm in range(2):
                cmd = a[:,arm]
                advance = (key & (cmd==3)) | (door & (cmd==5))
                wait = (key|door) & ~advance
                effect = np.where(advance,np.log(p),np.where(wait,np.log1p(-p),0.))
                # At the key, forward/drop/toggle/done wait. At the locked door
                # forward/pickup/drop/done wait when holding the key.
                q = np.where(cmd==6,c,(1-c)/3)
                if arm==0:
                    q = np.where(key,.25,q)
                conditional = np.where(wait,np.log(q),0.)
                residual = max(residual,abs(lp[:,arm]-effect-conditional).max(),abs(lp[:,2]-effect).max())
                effects.append(effect)
            effect_diff = max(effect_diff,abs(effects[0]-effects[1]).max())
            if frame is None and (key & (a[:,0]!=a[:,1])).any():
                t = int(np.flatnonzero(key & (a[:,0]!=a[:,1]))[0])
                env = new_env()
                dk = reset(env,layout)
                for ac in a[:t,0]:
                    env.step(int(ac))
                assert tuple(s[t])==state(env,*dk)
                check_classes(env,*dk)
                frame = env.get_frame(highlight=False,tile_size=32)
                desc = dict(layout=int(layout), episode=len(scores), step=t,
                            state=s[t].tolist(),commands=a[t].tolist(),classes=classes(tuple(s[t])).tolist())
                env.close()
            scores.append(lp.mean(0)); returns.append(utility)
            steps += size
            s0 += size+1
            a0 += size
scores = np.array(scores)
np.testing.assert_allclose(scores,np.load(pool/'pool.npz')['score'])
assert len(scores)==1024 and residual<1e-12 and effect_diff==0
tie = np.random.default_rng(np.random.SeedSequence([1147931,2,0])).random(len(scores))
ranks = [np.argsort(np.lexsort((tie,-np.round(x,12))))+1 for x in scores[:,:2].T]
ok = np.array(returns)>0
control = pd.read_csv(root/'results/uniform_replication/per_arm.csv')
cov = control.assign(hit=control.success_timeout>0).groupby('arm').hit.sum()
print(cov, desc)
fig, axes = plt.subplots(1,3,figsize=(9,2.85),layout='constrained')
ax,b,h = axes
ax.imshow(frame); ax.axis('off'); ax.set_title('(a) Recorded key decision')
b.scatter(ranks[0][~ok],ranks[1][~ok],s=4,color='#9daab0',label='Timeout',alpha=.55)
b.scatter(ranks[0][ok],ranks[1][ok],s=30,color='#ad481e',label='Success',edgecolors='black',linewidths=.3)
b.plot([1,1024],[1,1024],lw=.6,color='black',ls='--'); b.legend(fontsize=7); b.set(xlabel='Rank under A (1 = first)',ylabel='Rank under B',title='(b) Primary pool 0')
vals=[cov[x] for x in ('A','uniform','B')]
bars=h.bar(['A','Uniform','B'],vals,color=['#205969','#a4b8bc','#ad481e'])
h.bar_label(bars); h.set(ylim=(0,26),ylabel='Pools with a revealing pair',title='(c) Later 24 pools')
fig.savefig(here/'mechanism.pdf')
(here/'score_audit.json').write_text(json.dumps(dict(example=desc,steps=int(steps),episodes=len(scores),successes=int(ok.sum()),max_log_residual=residual,max_effect_difference=effect_diff),indent=2))

