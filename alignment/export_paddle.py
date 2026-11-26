from pathlib import Path
import json, hashlib, sys, os
ROOT=Path('/root/baidu_98_CFD/PaddleCFD')
OUT=ROOT/'output/UPT/torch_alignment/20261126'
RUN=ROOT/'output/UPT/stage1/woo6a86d'
sys.path.insert(0,str(ROOT/'examples/UPT'))
import eval as ev
ev.import_runtime_deps();ev.setup_imports()
import paddle_utils
import numpy as np, paddle
from utils.data_container import DataContainer
from utils.seed import set_seed
paddle.set_device('gpu:0');set_seed(0)
hp=ev.load_hp(RUN)
ds=ev.build_dataset(ROOT,hp,'test');dc=DataContainer(test=ds)
model=ev.build_model(hp,dc,'gpu:0');ev.load_checkpoint(model,RUN,'best_model.loss.test.total')
(OUT/'hp.json').write_text(json.dumps(hp,indent=2))
state={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
np.savez(OUT/'paddle_weights.npz',**state)
print('WEIGHTS_EXPORTED',len(state),sum(v.nbytes for v in state.values()),flush=True)
wrapped,collator=ev.make_data(model,dc,'test')
x,y,q=ev.prepare_sample_inputs(wrapped,collator,0,'gpu:0')
np.savez(OUT/'sample0.npz',**{k:v.cpu().numpy() for k,v in x.items() if v is not None},target=y.cpu().numpy())
with paddle.no_grad(): pred=model(**x)['x_hat'].squeeze(1)
loss=paddle.mean((pred-y)**2)
np.savez(OUT/'paddle_forward0.npz',prediction=pred.cpu().numpy(),target=y.cpu().numpy())
r=dict(loss=float(loss),finite=bool(paddle.all(paddle.isfinite(pred))),precision='default FP32 with existing BF16 attention casts',paddle=paddle.__version__,count=int(y.numel()))
(OUT/'paddle_forward0.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
