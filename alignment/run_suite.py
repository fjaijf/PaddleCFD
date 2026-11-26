import os,sys,subprocess,json,time
from pathlib import Path
O=Path(__file__).resolve().parent
ROOT=O.parents[3]
python={'torch':str(O/'torch_env/bin/python'),'paddle':'/home/vipuser/anaconda3/envs/paddlecfd/bin/python'}
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NVIDIA_TF32_OVERRIDE='0',PYTHONUNBUFFERED='1')
for k in list(env):
 if k.startswith(('FLAGS_','SOT_')):env.pop(k)
tasks=[
 ('init','torch',['--task','init','--tag','initialization']),
 ('forward_torch','torch',['--task','eval','--tag','forward']),
 ('forward_paddle','paddle',['--task','eval','--tag','forward']),
 ('grad_torch','torch',['--task','grad','--tag','forward']),
 ('grad_paddle','paddle',['--task','grad','--tag','forward']),
 ('fp32_control_paddle','paddle',['--task','eval','--tag','fp32_control','--precision','fp32_control']),
 ('train_torch','torch',['--task','train','--tag','training_bf16','--precision','bf16','--weights','random_weights.npz']),
 ('train_paddle','paddle',['--task','train','--tag','training_bf16','--precision','bf16','--weights','random_weights.npz']),
]
results=[]
for name,b,extra in tasks:
 if name.startswith('train') and not (O/'random_weights.npz').exists():continue
 cmd=[python[b],str(O/'alignment_worker.py'),'--backend',b]+extra
 status=dict(state='running',task=name,completed=results,started=time.time(),command=cmd);(O/'suite_status.json').write_text(json.dumps(status,indent=2))
 print('START',name,flush=True);t=time.time()
 with (O/f'{name}.log').open('w') as f:
  proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT);status['pid']=proc.pid;(O/'suite_status.json').write_text(json.dumps(status,indent=2))
  try:code=proc.wait(timeout=3600)
  except subprocess.TimeoutExpired:proc.terminate();code=proc.wait(timeout=30)
 r=dict(task=name,exit_code=code,seconds=time.time()-t);results.append(r);print('FINISHED',r,flush=True)
(O/'suite_status.json').write_text(json.dumps(dict(state='complete',completed=results),indent=2))
