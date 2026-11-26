import os,json,subprocess,time,hashlib
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent;D=O/'pr_candidate_validation';D.mkdir(exist_ok=True)
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',NVIDIA_TF32_OVERRIDE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
for k in list(env):
 if k.startswith(('FLAGS_','SOT_')):env.pop(k)
results=[]
for name,args in [('eval',['--task','eval','--tag','pr_candidate_validation/eval']),('batch16_grad',['--task','grad','--tag','pr_candidate_validation/batch16_grad','--batch16-probe'])]:
 (D/'status.json').write_text(json.dumps(dict(state='running',task=name,completed=results)))
 with (D/(name+'.log')).open('w') as f:
  code=subprocess.call(['/home/vipuser/anaconda3/envs/paddlecfd/bin/python',str(O/'pr_candidate_worker.py'),'--backend','paddle']+args,cwd=O.parents[3],env=env,stdout=f,stderr=subprocess.STDOUT)
 results.append(dict(task=name,exit_code=code));assert code==0,results
with np.load(O/'forward/paddle/eval_predictions.npz') as a,np.load(D/'eval/paddle/eval_predictions.npz') as b:
 forward=dict(count=189,bitwise_equal=bool(np.array_equal(a['prediction'],b['prediction'])),max_absolute_diff=float(np.max(np.abs(a['prediction']-b['prediction']))))
with np.load(O/'optimized_batch16/paddle/gradients.npz') as a,np.load(D/'batch16_grad/paddle/gradients.npz') as b:
 assert set(a.files)==set(b.files)
 grad=dict(parameters=len(a.files),max_absolute_diff=max(float(np.max(np.abs(a[k]-b[k]))) for k in a.files),bitwise_equal=all(np.array_equal(a[k],b[k]) for k in a.files))
assert forward['bitwise_equal'] and grad['max_absolute_diff']<1e-6
v=json.loads((O/'pr_candidate_source/source_validation.json').read_text())
for f in v['files']:assert hashlib.sha256((O/'pr_candidate_source'/f['path']).read_bytes()).hexdigest()==f['sha256']
r=dict(state='complete',completed=results,forward_against_previously_tested_optimized_source=forward,batch16_grad_against_previously_tested_optimized_source=grad,candidate_sources_verified=True)
(D/'status.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
