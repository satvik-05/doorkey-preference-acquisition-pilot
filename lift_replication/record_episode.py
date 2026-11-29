"""Lift episode recorder. Summary scores for acquisition are computed after collection."""
import os
from pathlib import Path
import tempfile
import numpy as np
import torch

def record(env, net, center, scale, seed, destination, *, reset, inputs, params, horizon):
    destination=Path(destination)
    obs=reset(env,seed)
    rng=np.random.default_rng([seed,7707])
    rows=[]
    def positions(obs):
        return np.r_[obs['robot0_eef_pos'],env.sim.data.body_xpos[env.cube_body_id,2]].copy()
    start=positions(obs)
    with torch.inference_mode():
        for _ in range(horizon):
            z=torch.from_numpy(((inputs(obs)-center)/scale).astype(np.float32))
            mu,ls=params(net,z)
            mu,ls=mu.numpy(),ls.numpy()
            eps=rng.normal(size=7)
            latent=mu+np.exp(ls)*eps
            action=np.tanh(latent)
            lp=-.5*(eps**2+np.log(2*np.pi))-ls-2*(np.log(2)-latent-np.logaddexp(0,-2*latent))
            obs,_,done,_=env.step(action)
            hit=bool(env._check_success())
            grasp=env._check_grasp(gripper=env.robots[0].gripper,object_geoms=env.cube)
            rows.append((lp,positions(obs),bool(grasp),action))
            if hit or done:
                break
    densities,post,grasps,actions=map(np.asarray,zip(*rows))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent,delete=False) as f:
        np.savez_compressed(f,reset_seed=seed,success=int(hit),log_density=densities,
                            initial_xyz_height=start,post_xyz_height=post,
                            post_grasp=grasps,action=actions)
    os.replace(f.name,destination)
