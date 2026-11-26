"""Summarize actual outputs; no assumed pass when data is absent."""
import json,hashlib,zipfile,statistics,math
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
r={}
def read(p):return json.loads((O/p).read_text())
def comparison(tag,torch_tag=None):
 t=read(f'{torch_tag or tag}/torch/eval.json');p=read(f'{tag}/paddle/eval.json');td=np.load(O/f'{torch_tag or tag}/torch/eval_predictions.npz');pd=np.load(O/f'{tag}/paddle/eval_predictions.npz')
 assert np.array_equal(td['target'],pd['target']);assert np.array_equal(td['offsets'],pd['offsets'])
 a=td['prediction'].astype('float64');b=pd['prediction'].astype('float64');ld=np.asarray([x['loss'] for x in p['samples']])-np.asarray([x['loss'] for x in t['samples']])
 return dict(torch_metric=t['mean_sample_mse'],paddle_metric=p['mean_sample_mse'],metric_absolute_diff=abs(t['mean_sample_mse']-p['mean_sample_mse']),metric_relative_diff_percent=abs(p['mean_sample_mse']/t['mean_sample_mse']-1)*100,max_sample_loss_absolute_diff=float(np.max(np.abs(ld))),mean_sample_loss_absolute_diff=float(np.mean(np.abs(ld))),samples_above_loss_atol_1e4=int(np.sum(np.abs(ld)>1e-4)),first_sample_loss_diff=float(ld[0]),prediction_relative_l2=float(np.linalg.norm(b-a)/np.linalg.norm(a)),prediction_max_absolute_diff=float(np.max(np.abs(b-a))),samples=len(ld),forward_atol_1e4_pass=bool(np.all(np.abs(ld)<=1e-4)),metric_relative_0_2_percent_pass=bool(abs(p['mean_sample_mse']/t['mean_sample_mse']-1)<=.002))
if (O/'forward/paddle/eval.json').exists() and (O/'forward/torch/eval.json').exists():r['default_forward']=comparison('forward')
if (O/'fp32_control/paddle/eval.json').exists():r['fp32_control_forward']=comparison('fp32_control','forward')
if (O/'forward/paddle/gradients.npz').exists() and (O/'forward/torch/gradients.npz').exists():
 a=np.load(O/'forward/torch/gradients.npz');b=np.load(O/'forward/paddle/gradients.npz');assert set(a.files)==set(b.files);rows=[];sum_sq=0.;ref_sq=0.
 for k in a.files:
  x=a[k].astype('float64');y=b[k].astype('float64');d=y-x;ds=float(np.sum(d*d));xs=float(np.sum(x*x));sum_sq+=ds;ref_sq+=xs
  rows.append(dict(name=k,max_absolute_diff=float(np.max(np.abs(d))),relative_l2=math.sqrt(ds/max(xs,1e-300)),ref_l2=math.sqrt(xs),diff_l2=math.sqrt(ds)))
 r['default_backward_probe']=dict(parameters=len(rows),global_relative_l2=math.sqrt(sum_sq/ref_sq),torch_loss=read('forward/torch/gradient.json')['loss'],paddle_loss=read('forward/paddle/gradient.json')['loss'],worst_by_absolute_diff=sorted(rows,key=lambda x:x['max_absolute_diff'],reverse=True)[:10])
 (O/'gradient_comparison.json').write_text(json.dumps(rows,indent=2))
if (O/'training_bf16/paddle/training.json').exists() and (O/'training_bf16/torch/training.json').exists():
 t=read('training_bf16/torch/training.json');p=read('training_bf16/paddle/training.json');n=min(len(t['rows']),len(p['rows']));rows=[]
 for a,b in zip(t['rows'],p['rows']):
  assert all(a[k]==b[k] for k in ['step','epoch','samples','lr']);rows.append(dict(step=a['step'],epoch=a['epoch'],lr=a['lr'],torch_loss=a['loss'],paddle_loss=b['loss'],absolute_diff=abs(a['loss']-b['loss']),relative_diff_percent=abs(b['loss']/a['loss']-1)*100))
 init_t=read('training_bf16/torch/train_initial.json');init_p=read('training_bf16/paddle/train_initial.json')
 v=dict(completed_epochs_torch=t['completed_epochs'],completed_epochs_paddle=p['completed_epochs'],updates_compared=n,initial_weights_identical=init_t['canonical_state_sha256']==init_p['canonical_state_sha256'],drop_path_masks_identical=t['mask_sha256']==p['mask_sha256'],mask_calls_torch=t['mask_calls'],mask_calls_paddle=p['mask_calls'],max_update_loss_absolute_diff=max(x['absolute_diff'] for x in rows),mean_update_loss_absolute_diff=float(np.mean([x['absolute_diff'] for x in rows])),updates_above_diagnostic_atol_1e4=sum(x['absolute_diff']>1e-4 for x in rows),diagnostic_atol_1e4_pass=all(x['absolute_diff']<=1e-4 for x in rows),note='Screenshot gives no numeric backward-loss tolerance; 1e-4 here is a conservative diagnostic, not an agreed acceptance tolerance.',epoch_means=[],epoch_metrics=[])
 for epoch in [1,2]:
  q=[x for x in rows if x['epoch']==epoch]
  if q:
   tm=float(np.mean([x['torch_loss'] for x in q]));pm=float(np.mean([x['paddle_loss'] for x in q]));v['epoch_means'].append(dict(epoch=epoch,torch_loss=tm,paddle_loss=pm,absolute_diff=abs(pm-tm),relative_diff_percent=abs(pm/tm-1)*100))
  tp=O/f'training_bf16/torch/epoch{epoch}_eval.json';pp=O/f'training_bf16/paddle/epoch{epoch}_eval.json'
  if tp.exists() and pp.exists():
   a=json.loads(tp.read_text());b=json.loads(pp.read_text());v['epoch_metrics'].append(dict(epoch=epoch,torch_metric=a['mean_sample_mse'],paddle_metric=b['mean_sample_mse'],absolute_diff=abs(a['mean_sample_mse']-b['mean_sample_mse']),relative_diff_percent=abs(b['mean_sample_mse']/a['mean_sample_mse']-1)*100,relative_0_2_percent_pass=abs(b['mean_sample_mse']/a['mean_sample_mse']-1)<=.002))
 r['bf16_training']=v
 import csv
 with (O/'training_loss_comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
r['requirements_interpretation']={'forward':'Conservative |loss_paddle-loss_torch| <=1e-4 on all 189 test samples','metric':'Report absolute metric difference and relative difference; 0.2% relative provisional threshold','training':'Two full passes over all 700 training samples, 44 updates; same initialization, optimizer settings, sample order and DropPath draws; native BF16 autocast; independent harness, not the original trainer CLI','final_convergence':'Two epochs do not establish final converged accuracy; no claim of full reproduction acceptance'}
(O/'comparison.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
