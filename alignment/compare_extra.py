import json,math
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
r={}
def gradients(pa,pb):
 with np.load(pa) as a,np.load(pb) as b:
  assert set(a.files)==set(b.files);sq=0.;ref=0.;mx=0.;exact=True
  for k in a.files:
   x=a[k].astype(np.float64);y=b[k].astype(np.float64);d=y-x;sq+=float(np.sum(d*d));ref+=float(np.sum(x*x));mx=max(mx,float(np.max(np.abs(d))));exact=exact and np.array_equal(x,y)
 return dict(parameters=len(a.files),max_absolute_diff=mx,global_relative_l2=math.sqrt(sq/ref),all_parameters_bitwise_equal=exact)
if (O/'fp32_control/paddle/gradients.npz').exists():r['fp32_control_gradient']=gradients(O/'forward/torch/gradients.npz',O/'fp32_control/paddle/gradients.npz')
if (O/'legacy/paddle/eval_predictions.npz').exists():
 with np.load(O/'legacy/paddle/eval_predictions.npz') as a,np.load(O/'forward/paddle/eval_predictions.npz') as b:
  assert np.array_equal(a['target'],b['target']);d=b['prediction'].astype('float64')-a['prediction'].astype('float64');r['optimization_inference_regression']=dict(samples=189,max_absolute_diff=float(np.max(np.abs(d))),bitwise_equal=bool(np.array_equal(a['prediction'],b['prediction'])))
if (O/'legacy_batch16/paddle/gradients.npz').exists() and (O/'optimized_batch16/paddle/gradients.npz').exists():
 r['optimization_batch16_gradient_regression']=gradients(O/'legacy_batch16/paddle/gradients.npz',O/'optimized_batch16/paddle/gradients.npz')
 a=json.loads((O/'legacy_batch16/paddle/gradient.json').read_text());b=json.loads((O/'optimized_batch16/paddle/gradient.json').read_text());r['optimization_batch16_loss_regression']=dict(legacy_loss=a['loss'],optimized_loss=b['loss'],absolute_difference=abs(a['loss']-b['loss']))
(O/'extra_comparison.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
