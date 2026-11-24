"""Development-only positive-path integration check. Not called in the pilot notebook."""
from tempfile import TemporaryDirectory
from h6_run import *

def main():
    torch.set_num_threads(1);torch.manual_seed(7)
    trainbank,replaybank,planning,panelbank,testbank=banks(1,True)
    early,late=Net(),Net();env=new_env()
    with TemporaryDirectory() as folder:
        root=Path(folder);states=[];actions=[];length=[];rr=[]
        for j in range(16):
            dk=reset(env,replaybank[j%len(replaybank)]);s=state(env,*dk)
            states.append(s);n=0
            while True:
                if j==0 and n==H-1:check_classes(env,*dk)
                a=6 if j%2==0 else route(s[:-1])
                _,r,term,cut,_=env.step(a);actions.append(a);n+=1
                s=state(env,*dk);states.append(s)
                if term or cut:break
            length.append(n);rr.append(r)
        assert sum(np.array(rr)>0)==8
        shard=root/'validation.npz';npz(shard,s=states,a=actions,length=length,r=rr)
        data=scores([shard],early,late)
        result=analyze(7,data,planning,testbank,panelbank,root,4)
        assert result['status']=='fit' and result['library_spread']>0
        assert all(v['panel_n']>0 for v in result['arms'].values())
        print('PASS: actual successes/timeouts, class checks, four samplers, preference fits, controllers, panel, held-out return.')
    env.close()
if __name__=='__main__':main()
