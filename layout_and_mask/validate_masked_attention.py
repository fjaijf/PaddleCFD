from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'examples/UPT'))
import benchmark_inference_cinn as benchmark
os.environ.update(benchmark.make_env('cinn','0'))
import eval as e
e.import_runtime_deps();e.setup_imports()
import paddle_utils
import paddle
from kappamodules.attention import PerceiverAttention1d
paddle.set_device('gpu:0');paddle.seed(123)
attention=PerceiverAttention1d(dim=32,num_heads=4);attention.eval()
q=paddle.randn([2,7,32]);kv=paddle.randn([2,9,32])
mask=(paddle.arange(9).reshape([1,1,1,9])<paddle.to_tensor([9,6]).reshape([2,1,1,1]))
with paddle.no_grad():
 actual=attention(q,kv,attn_mask=mask)
 expected=paddle.concat([attention(q[:1],kv[:1]),attention(q[1:],kv[1:,:6])],axis=0)
 assert paddle.isfinite(actual).all().item()
 assert paddle.allclose(actual,expected,rtol=2e-3,atol=2e-4).item(),float(paddle.max(paddle.abs(actual-expected)))
 compiled=paddle.jit.to_static(attention,backend='CINN')
 static=compiled(q,kv,attn_mask=mask)
 assert paddle.isfinite(static).all().item()
 assert paddle.allclose(actual,static,rtol=2e-3,atol=2e-4).item(),float(paddle.max(paddle.abs(actual-static)))
result={'passed':True,'masked_batch_vs_unpadded_max_abs_diff':float(paddle.max(paddle.abs(actual-expected))),'dynamic_vs_cinn_max_abs_diff':float(paddle.max(paddle.abs(actual-static))),'rtol':2e-3,'atol':2e-4}
Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
