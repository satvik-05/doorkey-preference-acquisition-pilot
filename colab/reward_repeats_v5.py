"""Post-hoc diagnosis of frozen v4 rewards; no new labels, replay collection or reward fitting."""
import pandas as pd
from repair_ppo import blocks
from repair_v2 import digest
from diagnose_v1 import probe
from h6_run import *

def step_features(ss):
    a,b=ss[:-1],ss[1:]; goal=(b[:,0]==4)&(b[:,1]==4); moved=(a[:,:2]!=b[:,:2]).any(1)
    return np.column_stack((np.full(len(a),.01),goal,goal*b[:,10]/H,b[:,9]>a[:,9],b[:,9]<a[:,9],b[:,5]>a[:,5],b[:,6]<a[:,6],moved/100,
        (a[:,2]!=b[:,2])/100,(b[:,0]==b[:,3])/100,b[:,9]/100,(~moved)/100))

def audit(seed,p,out):
    d=readnp(p/'scores.npz');F,R=d['phi'],d['utility'];arms='AB'; W=np.stack([readnp(p/a/'reward.npz')['w'] for a in arms],axis=1)
    V=F@W;pairs=[];summ=[];stats=[];episodes=[];idx=0
    for sh in sorted(p.glob('replay_*.npz')):
        shard=readnp(sh);off=0
        for n,r,l in zip(shard['length'],shard['r'],shard['layout']):
            ss=shard['s'][off:off+n+1];off+=n+1
            X=step_features(ss); assert np.allclose(X.sum(0),F[idx]) and r==R[idx]
            rew=X@W
            idle=(ss[:-1,:-1]==ss[1:,:-1]).all(axis=1) # compare physical state ignoring elapsed time
            episodes.append(dict(seed=seed,episode=idx,layout=int(l),length=int(n),native=float(r),idle_fraction=float(idle.mean()),A=V[idx,0],B=V[idx,1]))
            for event,mask in [('unchanged',idle),('picked_up',X[:,3]>0),('unlocked',X[:,6]>0),('goal',X[:,1]>0)]:
                if mask.any(): stats.append([event,int(mask.sum()),*rew[mask].sum(axis=0)])
            idx+=1
        assert off==len(shard['s'])
    assert idx==len(R)
    for j,arm in enumerate(arms):
        q=readnp(p/f'queries_{arm}.npz');ids=q['ids'];y=q['y'];assert np.array_equal(y,(1+np.sign(R[ids[:,0]]-R[ids[:,1]]))/2)
        for k,((i,h),label) in enumerate(zip(ids,y)):
            pairs.append(dict(seed=seed,arm=arm,pair=k,left=int(i),right=int(h),left_native=R[i],right_native=R[h],label=label,
                       A_margin=V[i,0]-V[h,0],B_margin=V[i,1]-V[h,1]))
        win=V[R>0,j];fail=V[R==0,j]
        m=win[:,None]-fail if len(win) and len(fail) else np.array([])
        summ.append(dict(seed=seed,arm=arm,non_ties=int(sum(y!=.5)),selected_successes=int(sum(R[ids.ravel()]>0)),
                         success_vs_timeout_rank_accuracy=float(np.mean((m>1e-10)+.5*(abs(m)<=1e-10))) if m.size else None,
                         success_minus_timeout_mean_score=float(m.mean()) if m.size else None))
    tab=pd.DataFrame(stats,columns=['event','steps','A','B']).groupby('event').sum().reset_index()
    for a in arms:tab[a]=tab[a]/tab.steps
    tab['seed']=seed
    return summ,pairs,episodes,tab

def run(v1,v4,out):
    torch.set_num_threads(1);cfg=json.loads((v1/'manifest.json').read_text());v=json.loads((v4/'manifest.json').read_text())
    decision=json.loads((v4/'decision.json').read_text());tiny=cfg['smoke']; seeds=cfg['seeds'];bank=cfg['bank']
    if not decision['coverage_pass'] or 'paired' not in decision:raise ValueError('Completed v4 A/B results required.')
    assert v['archive']==digest(v1/'manifest.json')
    if not tiny:assert seeds==[103,211,307] and cfg['episodes']==1024 and cfg['labels']==128
    for src in (v1,v4):
        if out.resolve()==src.resolve() or src.resolve() in out.resolve().parents:raise ValueError('Separate output folder required.')
    out.mkdir(parents=True,exist_ok=True);root=Path(__file__).parent
    offsets=[101000,201000,301000] if not tiny else [101000]
    files=[v4/'manifest.json',v4/'decision.json']
    for s in seeds:
        p=v4/f'seed_{s}'
        files.extend([p/'scores.npz',*sorted(p.glob('replay_*.npz'))]+[p/f'queries_{a}.npz' for a in 'AB']+[p/a/'reward.npz' for a in 'AB'])
    design=dict(inputs={str(f.relative_to(v4)):digest(f) for f in files},seeds=seeds,offsets=offsets,
                code={f:digest(root/f) for f in ('h6_run.py','h6_env.py','repair_ppo.py','diagnose_v1.py','reward_repeats_v5.py')},
                versions={k:md.version(k) for k in cfg['versions']},eval_seed_offset=41000)
    assert [design['code'][k] for k in ('h6_env.py','h6_run.py')]==cfg['source']
    path=out/'design.json'
    if path.exists() and json.loads(path.read_text())!=design:raise ValueError('Cache mismatch; choose new output folder')
    savejson(path,design)
    summaries=[];pairs=[];episodes=[];events=[]
    for s in seeds:
        su,pa,ep,ev=audit(s,v4/f'seed_{s}',out);summaries+=su;pairs+=pa;episodes+=ep;events.append(ev)
    for name,table in [('reward_audit',summaries),('query_partners',pairs),('replay_scores',episodes),('step_rewards',pd.concat(events))]:
        pd.DataFrame(table).to_csv(out/(name+'.csv'),index=False)
    original={a['seed']:a['B_minus_A'] for a in decision['paired']};rows=[]
    for u,s in enumerate(seeds):
        for repeat,offset in enumerate(offsets,1):
            vals={}
            for arm in 'AB':
                w=readnp(v4/f'seed_{s}'/arm/'reward.npz')['w']
                @lru_cache(maxsize=40000)
                def learned(st,ns):return float(feature_sum([st,ns])@w)
                p=out/f'seed_{s}'/f'repeat_{repeat}'/arm;p.mkdir(parents=True,exist_ok=True)
                if not (p/'eval.npz').exists():
                    actor=blocks(s+offset,bank[0],p,tiny,range(4),reward=learned)
                    npz(p/'eval.npz',r=probe(actor,s+41000,bank[4+u],1))
                r=readnp(p/'eval.npz')['r'];vals[arm]=float(r.mean());vals[arm+'_success']=float((r>0).mean())
            row=dict(seed=s,repeat=repeat,training_seed=s+offset,**vals,B_minus_A=vals['B']-vals['A']);rows.append(row);info(row)
            pd.DataFrame(rows).to_csv(out/'paired_repeats.csv',index=False)
    report=[]
    for s in seeds:
        ds=[r['B_minus_A'] for r in rows if r['seed']==s]
        report.append(dict(seed=s,original=original[s],new_repeats=len(ds),new_mean=float(np.mean(ds)),new_min=min(ds),new_max=max(ds),
                           new_negative=sum(x<0 for x in ds),new_below_minus_005=sum(x<-.05 for x in ds)))
    savejson(out/'summary.json',dict(per_replay_seed=report,scope='Fixed rewards and layouts; optimizer repeats are not independent replay seeds.'));info(report)
if __name__=='__main__':run(*(Path(x) for x in sys.argv[1:]))
