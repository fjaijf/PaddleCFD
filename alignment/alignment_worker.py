"""UPT cross-framework checks. No CINN and no edits to either model source tree.
Randomness hooks replace only DropPath draws with shared NumPy draws.
"""
import os,sys,json,copy,argparse,hashlib,time,csv,contextlib,types
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
p=argparse.ArgumentParser();p.add_argument('--backend',choices=['torch','paddle'],required=True);p.add_argument('--task',choices=['init','eval','grad','train'],required=True);p.add_argument('--precision',choices=['default','fp32_control','bf16'],default='default');p.add_argument('--weights',default='paddle_weights.npz');p.add_argument('--tag',default='default');p.add_argument('--epochs',type=int,default=2);p.add_argument('--microbatch',type=int,default=16);p.add_argument('--limit',type=int);args=p.parse_args()
D=OUT/args.tag/args.backend;D.mkdir(parents=True,exist_ok=True)
hp=json.loads((OUT/'hp.json').read_text()); backend=args.backend
os.environ['NVIDIA_TF32_OVERRIDE']='0'

def strip(d):
 if isinstance(d,dict):return {k:strip(v) for k,v in d.items() if k not in ['optim','initializers']}
 if isinstance(d,list):return [strip(v) for v in d]
 return d

if backend=='torch':
 import torch
 fw=torch;torch.set_num_threads(1);torch.manual_seed(0)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 sys.path.insert(0,str(OUT/'upstream/UPT-main/src'))
 from models import model_from_kwargs
 kw=strip(hp['model']);kw['grid_encoder']['resolution']=[32]*3;kw['grid_encoder']['concat_pos_to_sdf']=True
 model=model_from_kwargs(**kw,input_shape=(None,3),output_shape=(None,1)).to('cuda')
 modules=dict(model.named_modules())
 transposed={k for k in model.state_dict() if k.endswith('.weight') and isinstance(modules.get(k.rsplit('.',1)[0]),torch.nn.Linear)}
 def cpu(v):return v.detach().float().cpu().numpy()
 def tensor(a):return torch.from_numpy(np.array(a,copy=True)).cuda()
 def context(amp=False):return torch.autocast('cuda',dtype=torch.bfloat16) if amp else contextlib.nullcontext()
 def no_grad():return torch.no_grad()
 def sync():torch.cuda.synchronize()
 def get_state():return {k:np.ascontiguousarray(cpu(v).T if k in transposed else cpu(v)) for k,v in model.state_dict().items()}
 def load_state(path):
  with np.load(path) as a:
   assert set(a.files)==set(model.state_dict())
   s={k:torch.from_numpy(np.array(a[k].T if k in transposed else a[k],copy=True)) for k in model.state_dict()}
  model.load_state_dict(s,strict=True)
else:
 sys.path.insert(0,str(ROOT/'examples/UPT'))
 import eval as ev
 ev.import_runtime_deps();ev.setup_imports()
 import paddle_utils
 import paddle
 fw=paddle;paddle.set_device('gpu:0');paddle.seed(0)
 from models import model_from_kwargs
 kw=strip(hp['model']);kw['grid_encoder']['resolution']=[32]*3;kw['grid_encoder']['concat_pos_to_sdf']=True
 model=model_from_kwargs(**kw,input_shape=(None,3),output_shape=(None,1)).to('gpu:0')
 def cpu(v):return v.detach().cast('float32').cpu().numpy()
 def tensor(a):return paddle.to_tensor(np.array(a,copy=True))
 def context(amp=False):return paddle.amp.auto_cast(enable=amp,dtype='bfloat16')
 def no_grad():return paddle.no_grad()
 def sync():paddle.device.cuda.synchronize()
 def get_state():return {k:cpu(v) for k,v in model.state_dict().items()}
 def load_state(path):
  with np.load(path) as a:
   assert set(a.files)==set(model.state_dict())
   s={k:paddle.to_tensor(a[k]) for k in model.state_dict()}
  model.set_state_dict(s)
 if args.precision=='fp32_control':
  # Diagnostic only: prevent the source's forced BF16 attention cast, select FP32 math SDPA.
  # Changes are in memory in this worker; repository sources remain byte-identical.
  from paddle.nn.functional.flash_attention import sdp_kernel
  for name,m in model.named_sublayers():
   if type(m).__name__.startswith(('DotProductAttention','PerceiverAttention')):
    orig=m.forward
    def make(orig):
     def f(*a,**kw):
      old=paddle.Tensor.cast
      def cast(x,dtype,*aa,**kk):
       if x.dtype==paddle.float32 and dtype in (paddle.bfloat16,'bfloat16'):return x
       return old(x,dtype,*aa,**kk)
      paddle.Tensor.cast=cast
      try:
       with sdp_kernel(enable_math=True,enable_flash=False,enable_mem_efficient=False):return orig(*a,**kw)
      finally:paddle.Tensor.cast=old
     return f
    m.forward=make(orig)

if args.task=='init':
 assert backend=='torch'
 for sub in model.submodels.values():sub.initialize_weights()
 np.savez(OUT/'random_weights.npz',**get_state())
 print('COMMON_RANDOM_INITIALIZATION_EXPORTED',flush=True);sys.exit(0)
def set_train():
 if backend=='paddle':paddle.nn.Layer.train(model)
 else:model.train()
load_state(OUT/args.weights);model.eval()
state=get_state();h=hashlib.sha256()
for k in sorted(state):h.update(k.encode());h.update(state[k].tobytes())
initial_hash=h.hexdigest();del state
(D/f'{args.task}_initial.json').write_text(json.dumps(dict(weights=args.weights,canonical_state_sha256=initial_hash,source_unchanged=True,backend_version=fw.__version__,precision=args.precision,compiler='none'),indent=2))

def sample(split,i):
 with np.load(OUT/'data'/split/f'{i:04d}.npz') as a:return {k:np.array(a[k],copy=True) for k in ['pressure','mesh_pos','sdf','query_pos']}

def collate(items):
 lens=[len(x['mesh_pos']) for x in items];qlens=[len(x['query_pos']) for x in items];b=len(items);ml=max(lens);ql=max(qlens)
 mesh=np.concatenate([x['mesh_pos'] for x in items]);queries=np.zeros((b,ql,3),np.float32);dense=np.zeros((b,ml),np.int64);mask=np.zeros((b,ml),bool);keep=[];ui=[];us=[];u=0;off=0
 for i,(x,n,q) in enumerate(zip(items,lens,qlens)):
  queries[i,:q]=x['query_pos'];dense[i,:n]=np.arange(off,off+n);mask[i,:n]=True;off+=n;keep.extend(range(i*ql,i*ql+q));ui.extend([u]*q);us.append(u);u+=1
  if q<ql:ui.extend([u]*(ql-q));u+=1
 x=dict(mesh_pos=mesh,sdf=np.stack([x['sdf'] for x in items]),query_pos=queries,batch_idx=np.repeat(np.arange(b,dtype=np.int64),lens),unbatch_idx=np.asarray(ui,np.int64),unbatch_select=np.asarray(us,np.int64))
 if backend=='paddle':
  x.update(mesh_dense_indices=dense,query_keep_indices=np.asarray(keep,np.int64))
  if not mask.all():x['mesh_dense_mask']=mask
 return {k:tensor(v) for k,v in x.items()},tensor(np.concatenate([i['pressure'].reshape(-1) for i in items]))

def mse(pred,y):return ((pred.float()-y.float())**2).mean() if backend=='torch' else ((pred.cast('float32')-y.cast('float32'))**2).mean()
def forward(x):return model(**x)['x_hat'].reshape([-1])

def evaluate(label,limit=None,amp=False):
 model.eval();rows=[];preds=[];targets=[];offsets=[0]
 n=189 if limit is None else min(189,limit)
 with no_grad():
  for i in range(n):
   x,y=collate([sample('test',i)])
   with context(amp):pred=forward(x);loss=mse(pred,y)
   a=cpu(pred);t=cpu(y);assert np.isfinite(a).all()
   rows.append(dict(index=i,loss=float(loss.item()),points=len(t)));preds.append(a);targets.append(t);offsets.append(offsets[-1]+len(t))
   if i%30==0:print('EVAL',label,i,rows[-1]['loss'],flush=True)
 result=dict(count=n,samples=rows,mean_sample_mse=float(np.mean([x['loss'] for x in rows])),precision=args.precision,amp=amp)
 a=np.concatenate(preds);t=np.concatenate(targets);err=(a.astype('float64')-t.astype('float64'))
 result['point_mse']=float(np.mean(err**2));result['physical_rmse']=float(np.sqrt(np.mean(err**2))*48.5743)
 result['physical_relative_l2']=float(np.linalg.norm(err*48.5743)/np.linalg.norm(t.astype('float64')*48.5743-36.3099))
 np.savez_compressed(D/f'{label}_predictions.npz',prediction=a,target=t,offsets=np.array(offsets))
 (D/f'{label}.json').write_text(json.dumps(result,indent=2));print('EVAL_COMPLETE',label,result['mean_sample_mse'],flush=True);return result

if args.task=='eval':evaluate('eval',args.limit,args.precision=='bf16');sys.exit(0)
if args.task=='grad':
 x,y=collate([sample('test',0)])
 with context(args.precision=='bf16'):pred=forward(x);loss=mse(pred,y)
 loss.backward();grads={}
 for k,v in model.named_parameters():
  if v.grad is not None:
   a=cpu(v.grad);grads[k]=np.ascontiguousarray(a.T if backend=='torch' and k in transposed else a)
 np.savez(D/'gradients.npz',**grads)
 (D/'gradient.json').write_text(json.dumps(dict(loss=float(loss.item()),parameters=len(grads),all_finite=all(np.isfinite(a).all() for a in grads.values())),indent=2));print('GRAD_COMPLETE',float(loss.item()),flush=True);sys.exit(0)

# The training algorithms remain native. Only DropPath random draws are synchronized.
mask_state={'batch':0};mask_hash=hashlib.sha256();mask_calls=[0]
mods=model.named_modules() if backend=='torch' else model.named_sublayers()
for name,m in list(mods):
 if type(m).__name__!='DropPath' or m.drop_prob==0:continue
 orig=m.forward
 def make_drop(orig,name):
  def f(*a,**kw):
   seed=int.from_bytes(hashlib.sha256(f'{mask_state["batch"]}:{name}'.encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
   def record(arr):mask_hash.update(f'{mask_state["batch"]}:{name}'.encode());mask_hash.update(np.asarray(arr).tobytes());mask_calls[0]+=1
   if backend=='torch':
    oldb=torch.Tensor.bernoulli_;oldp=torch.randperm
    def bern(x,p=0.5,**kwargs):
     arr=(rng.random(tuple(x.shape)).astype(np.float32)<p).astype(np.float32);record(arr);x.copy_(torch.as_tensor(arr,device=x.device,dtype=x.dtype));return x
    def perm(n,*aa,**kw):
     arr=rng.permutation(n).astype(np.int64);record(arr);return torch.as_tensor(arr,device=kw.get('device','cuda'),dtype=kw.get('dtype',torch.int64))
    torch.Tensor.bernoulli_=bern;torch.randperm=perm
    try:return orig(*a,**kw)
    finally:torch.Tensor.bernoulli_=oldb;torch.randperm=oldp
   else:
    oldr=paddle.rand;oldp=paddle.randperm
    def rand(shape,dtype='float32',**kw):
     arr=rng.random(tuple(shape)).astype(np.float32);record((arr<0.8).astype(np.float32));return paddle.to_tensor(arr,dtype=dtype)
    def perm(n,dtype='int64',**kw):
     arr=rng.permutation(n).astype(np.int64);record(arr);return paddle.to_tensor(arr,dtype=dtype)
    paddle.rand=rand;paddle.randperm=perm
    try:return orig(*a,**kw)
    finally:paddle.rand=oldr;paddle.randperm=oldp
  return f
 m.forward=make_drop(orig,name)

params=list(model.named_parameters());wd_names=[];no_wd_names=[]
for name,v in params:
 exclude=(v.ndim<=1 or name.endswith('.bias') or name.endswith('.type_token') or name.endswith('.block.query') or name.endswith('.pos_tokens'))
 (no_wd_names if exclude else wd_names).append(name)
param_dict=dict(params)
groups=[dict(params=[param_dict[k] for k in wd_names],weight_decay=0.05),dict(params=[param_dict[k] for k in no_wd_names],weight_decay=0.)]
if backend=='torch':optim=torch.optim.AdamW(groups,lr=5e-4,betas=(.9,.999),eps=1e-8,foreach=False)
else:optim=paddle.optimizer.AdamW(learning_rate=5e-4,parameters=groups,beta1=.9,beta2=.999,epsilon=1e-8,weight_decay=.05)
(D/'optimizer_groups.json').write_text(json.dumps(dict(decay=wd_names,no_decay=no_wd_names),indent=2))
rows=[];batch_id=0;step=0;start=time.time();use_amp=args.precision=='bf16'
for epoch in range(args.epochs):
 order=np.random.default_rng(20261126+epoch).permutation(700);epoch_rows=[];set_train()
 for b in range(0,700,32):
  ids=order[b:b+32];step+=1
  lr=5e-4*step/(50*22+1)
  if backend=='torch':
   for g in optim.param_groups:g['lr']=lr
   optim.zero_grad(set_to_none=True)
  else:optim.set_lr(lr);optim.clear_grad()
  total_points=sum(len(sample('train',int(i))['pressure']) for i in ids);step_loss=0.;count=0
  for mb in range(0,len(ids),args.microbatch):
   sub=ids[mb:mb+args.microbatch];items=[sample('train',int(i)) for i in sub];x,y=collate(items);mask_state['batch']=batch_id;batch_id+=1
   with context(use_amp):pred=forward(x);raw_loss=mse(pred,y);loss=raw_loss*(len(cpu(y))/total_points)
   loss.backward();step_loss+=float(raw_loss.item())*len(cpu(y))/total_points;count+=len(sub)
  optim.step();assert np.isfinite(step_loss),step_loss
  row=dict(epoch=epoch+1,step=step,samples=count,lr=lr,loss=step_loss,elapsed_seconds=time.time()-start);rows.append(row);epoch_rows.append(row)
  print('TRAIN',json.dumps(row),flush=True)
  with (D/'training.json').open('w') as f:json.dump(dict(rows=rows,completed_epochs=epoch,mask_sha256=mask_hash.hexdigest(),mask_calls=mask_calls[0]),f,indent=2)
 evaluate(f'epoch{epoch+1}_eval',args.limit,use_amp)
 (D/f'epoch{epoch+1}_training.json').write_text(json.dumps(dict(epoch=epoch+1,mean_loss=float(np.mean([x['loss'] for x in epoch_rows])),updates=len(epoch_rows),mask_sha256=mask_hash.hexdigest(),mask_calls=mask_calls[0]),indent=2))
model.eval();np.savez(D/'trained_weights.npz',**get_state())
(D/'training.json').write_text(json.dumps(dict(rows=rows,completed_epochs=args.epochs,mask_sha256=mask_hash.hexdigest(),mask_calls=mask_calls[0],initial_hash=initial_hash),indent=2));print('TRAINING_COMPLETE',backend,flush=True)
