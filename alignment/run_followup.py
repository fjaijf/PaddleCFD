import subprocess,os,json,time
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[3];pp='/home/vipuser/anaconda3/envs/paddlecfd/bin/python'
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',NVIDIA_TF32_OVERRIDE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
for k in list(env):
 if k.startswith(('FLAGS_','SOT_')):env.pop(k)
old=O/'train_paddle.log'
if old.exists() and not (O/'train_paddle_mode_api_failure.log').exists():old.rename(O/'train_paddle_mode_api_failure.log')
tasks=[
('train_paddle_retry','alignment_worker.py',['--task','train','--tag','training_bf16','--precision','bf16','--weights','random_weights.npz']),
('grad_fp32_control','alignment_worker.py',['--task','grad','--tag','fp32_control','--precision','fp32_control']),
('legacy_forward','regression_worker.py',['--task','eval','--tag','legacy','--legacy-overlay']),
('legacy_batch16_grad','regression_worker.py',['--task','grad','--tag','legacy_batch16','--legacy-overlay','--batch16-probe']),
('optimized_batch16_grad','regression_worker.py',['--task','grad','--tag','optimized_batch16','--batch16-probe'])]
r=[]
for name,script,extra in tasks:
 status=dict(state='running',task=name,completed=r);(O/'followup_status.json').write_text(json.dumps(status,indent=2));print('START',name,flush=True);t=time.time()
 with (O/f'{name}.log').open('w') as f:
  proc=subprocess.Popen([pp,str(O/script),'--backend','paddle']+extra,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT);status['pid']=proc.pid;(O/'followup_status.json').write_text(json.dumps(status,indent=2));code=proc.wait(timeout=3600)
 a=dict(task=name,exit_code=code,seconds=time.time()-t);r.append(a);print('FINISHED',a,flush=True)
(O/'followup_status.json').write_text(json.dumps(dict(state='complete',completed=r),indent=2))
