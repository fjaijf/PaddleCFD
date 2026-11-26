from pathlib import Path
from types import SimpleNamespace
import sys,json
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT/'examples/UPT'))
import benchmark_inference_cinn as b
args=SimpleNamespace(seed=0,run_dir=ROOT/'output/UPT/stage1/woo6a86d',split='test',checkpoint='best_model.loss.test.total',worker_mode='none')
e,p,device,d,dc,m,w,c=b.prepare_runtime(args)
from kappadata.wrappers import ModeWrapper
results=[]
for ids,padded in [([0],False),([0,1,2],False),([0,0],False),([0,1,2],True)]:
 samples=[w[i] for i in ids]
 if padded:
  modified=[]
  for j,(values,sample_ctx) in enumerate(samples):
   values=list(values)
   for name in ['mesh_pos','query_pos','pressure']:
    index=e.MODE.split(' ').index(name)
    values[index]=values[index][:len(values[index])-j*17]
   modified.append((tuple(values),sample_ctx))
  samples=modified
 batch,ctx=c(samples)
 x={name:ModeWrapper.get_item(mode=e.MODE,item=name,batch=batch).to(device) for name in ['mesh_pos','sdf','query_pos']}
 x.update({key:ctx[key].to(device) for key in ['batch_idx','unbatch_idx','unbatch_select']})
 extra={key:ctx[key].to(device) if ctx[key] is not None else None for key in ['mesh_dense_indices','mesh_dense_mask','query_keep_indices']}
 with p.no_grad():
  old=m(**x)['x_hat'];new=m(**x,**extra)['x_hat']
 diff=float(p.max(p.abs(old-new)))
 assert p.allclose(old,new,rtol=1e-6,atol=1e-6).item(),(ids,diff)
 results.append({'synthetic_padding':padded,'samples':ids,'max_abs_diff':diff,'output_shape':list(new.shape),'has_padding':extra['mesh_dense_mask'] is not None})
 if len(ids)==3:
  named=list(m.named_parameters()); selected=[named[0],next((n,v) for n,v in named if 'mesh_encoder.mlp' in n and n.endswith('weight')),next((n,v) for n,v in named if 'latent' in n),named[-1]]
  m.clear_gradients();m(**x)['x_hat'].square().mean().backward()
  grads={n:v.grad.clone() for n,v in selected if v.grad is not None}
  m.clear_gradients();m(**x,**extra)['x_hat'].square().mean().backward()
  for n,v in selected:
   if n in grads:
    delta=float(p.max(p.abs(v.grad-grads[n])))
    assert p.allclose(v.grad,grads[n],rtol=1e-5,atol=1e-6).item(),(n,delta)
    results.append({'gradient_parameter':n,'max_abs_diff':delta})
  m.clear_gradients()
Path(__file__).with_name('validation.json').write_text(json.dumps({'passed':True,'checks':results},indent=2))
print(json.dumps(results,indent=2))
