"""Two complete FP32 epochs, original Torch versus Paddle FP32 control.
Reuses the audited alignment worker without editing either model tree.
"""
import os, sys, json, time, subprocess, hashlib
from pathlib import Path
O = Path(__file__).resolve().parent
R = O.parents[3]
D = O / 'training_fp32'
D.mkdir(exist_ok=True)
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES='0', NVIDIA_TF32_OVERRIDE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
for k in list(env):
    if k.startswith(('FLAGS_', 'SOT_')):
        env.pop(k)
files = [
'examples/UPT/datasets/collators/rans_simformer_nognn_collator.py',
'ppcfd/models/UPT/encoders/rans_perceiver.py',
'ppcfd/models/UPT/decoders/rans_perceiver.py',
'ppcfd/models/UPT/composite/rans_simformer_nognn_sdf_model.py',
'examples/UPT/trainers/rans_simformer_nognn_sdf_trainer.py',
'examples/UPT/eval.py',
'source/UPT/KappaModules/kappamodules/attention/perceiver_attention.py',
'source/UPT/KappaModules/kappamodules/attention/dot_product_attention.py',
]
def hashes():
    return {f: hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files}
before = hashes()
(D/'sources_before.json').write_text(json.dumps(before, indent=2))
results = []
for backend, python, precision in [
    ('paddle', '/home/vipuser/anaconda3/envs/paddlecfd/bin/python', 'fp32_control'),
    ('torch', str(O/'torch_env/bin/python'), 'default'),
]:
    cmd = [python, str(O/'alignment_worker.py'), '--backend', backend, '--task', 'train', '--tag', 'training_fp32', '--precision', precision, '--weights', 'random_weights.npz', '--epochs', '2', '--microbatch', '8']
    status = dict(state='running', backend=backend, command=cmd, completed=results, started=time.time())
    (D/'status.json').write_text(json.dumps(status, indent=2))
    print('START', backend, flush=True)
    t = time.time()
    with (D/f'train_{backend}.log').open('w') as log:
        proc = subprocess.Popen(cmd, cwd=R, env=env, stdout=log, stderr=subprocess.STDOUT)
        status['pid'] = proc.pid
        (D/'status.json').write_text(json.dumps(status, indent=2))
        code = proc.wait(timeout=3600)
    result = dict(backend=backend, exit_code=code, seconds=time.time()-t)
    results.append(result)
    print('FINISHED', result, flush=True)
    if code:
        break
final = hashes()
(D/'sources_after.json').write_text(json.dumps(final, indent=2))
status = dict(state='complete' if len(results)==2 and all(x['exit_code']==0 for x in results) else 'failed', completed=results, source_unchanged=before==final)
(D/'status.json').write_text(json.dumps(status, indent=2))
assert before == final, 'Model sources changed during test'

