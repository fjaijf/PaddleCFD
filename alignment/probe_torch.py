import sys,json,copy
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
SRC=OUT/'upstream/UPT-main/src'
sys.path.insert(0,str(SRC))
import torch
from models import model_from_kwargs

def clean(d):
 if isinstance(d,dict): return {k:clean(v) for k,v in d.items() if k not in ('optim','initializers')}
 if isinstance(d,list): return [clean(v) for v in d]
 return d
hp=json.loads((OUT/'hp.json').read_text())
kwargs=clean(hp['model']);kwargs['grid_encoder']['resolution']=[32]*3;kwargs['grid_encoder']['concat_pos_to_sdf']=True
model=model_from_kwargs(**kwargs,input_shape=(None,3),output_shape=(None,1)).to('cuda')
a=np.load(OUT/'paddle_weights.npz');state={};mapping=[]
modules=dict(model.named_modules())
for k,v in model.state_dict().items():
 z=a[k];layer=modules.get(k.rsplit('.',1)[0]);transpose=isinstance(layer,torch.nn.Linear) and k.endswith('.weight')
 if transpose:z=z.T
 assert tuple(z.shape)==tuple(v.shape),(k,z.shape,v.shape)
 state[k]=torch.from_numpy(np.array(z,copy=True));mapping.append(dict(name=k,shape=list(z.shape),transpose=transpose))
assert set(a.files)==set(state), (set(a.files)-set(state),set(state)-set(a.files))
model.load_state_dict(state,strict=True);model.eval()
(OUT/'weight_mapping.json').write_text(json.dumps(mapping,indent=2))
b=np.load(OUT/'sample0.npz')
x={k:torch.from_numpy(np.array(b[k],copy=True)).cuda() for k in ('mesh_pos','sdf','query_pos','batch_idx','unbatch_idx','unbatch_select')}
with torch.no_grad():pred=model(**x)['x_hat'].squeeze(1)
y=torch.from_numpy(b['target']).cuda();loss=((pred-y)**2).mean()
np.savez(OUT/'torch_forward0.npz',prediction=pred.cpu().numpy(),target=y.cpu().numpy())
r=dict(loss=loss.item(),finite=bool(torch.all(torch.isfinite(pred))),precision='default FP32',torch=torch.__version__,count=y.numel())
(OUT/'torch_forward0.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
