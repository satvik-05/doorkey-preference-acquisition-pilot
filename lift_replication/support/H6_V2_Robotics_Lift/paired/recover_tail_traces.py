"""Recover phase traces by re-executing archived A episodes, checking the original outcomes/scores."""
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run import P, new, reset, inputs, model, params, H, init

def block(path):
    old=pd.read_csv(path)
    weights=torch.load(P/'927-100.pt',weights_only=True)
    net=model(len(weights['center']));net.load_state_dict(weights['net']);net.eval()
    env=new(697);records=[]
    for row in old.itertuples():
        obs=reset(env,int(row.reset_seed));rng=np.random.default_rng([row.reset_seed,7707])
        traj=[]
        with torch.inference_mode():
            for t in range(1,H+1):
                z=torch.from_numpy(((inputs(obs)-weights['center'].numpy())/weights['scale'].numpy()).astype(np.float32))
                mu,ls=params(net,z);mu,ls=mu.numpy(),ls.numpy()
                eps=rng.normal(size=7);v=mu+np.exp(ls)*eps
                score=float(np.sum(-.5*(eps**2+np.log(2*np.pi))-ls-2*(np.log(2)-v-np.logaddexp(0,-2*v))))
                # Grasp flag before the action (two-sided grasp, not any collision).
                grasp=bool(env._check_grasp(gripper=env.robots[0].gripper,object_geoms=env.cube))
                traj.append((score,grasp))
                obs,_,done,_=env.step(np.tanh(v));hit=bool(env._check_success())
                if done or hit:break
        score,grasp=np.array(traj).T;grasp=grasp.astype(bool)
        assert hit==bool(row.success) and t==row.length,(row.reset_seed,t,hit)
        np.testing.assert_allclose(score.mean(),row.A,atol=1e-9,rtol=0)
        records.append(dict(trace=" ".join(repr(float(v)) for v in score),pool=row.pool,episode=row.episode,success=row.success,length=t,full=score.mean(),
                            prefix25=score[:25].mean(),grasp_ticks=grasp.sum(),
                            grasp_sum=score[grasp].sum(),other_sum=score[~grasp].sum()))
    env.close()
    return records
if __name__=='__main__':
    files=sorted(P.glob('eval-927-100-*-*.csv'))
    assert len(files)==24
    with mp.get_context('spawn').Pool(4,initializer=init) as pool:
        batches=pool.map(block,files,chunksize=1)
    d=pd.DataFrame([r for batch in batches for r in batch])
    d.to_csv(P/'tail_traces.csv',index=False)
    print(d.groupby(['pool','success'])[['full','prefix25','grasp_ticks']].mean())


