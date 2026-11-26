"""Verify and package completed two-epoch pure-FP32 alignment measurements."""
import json, csv, hashlib, zipfile, math
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=O/'training_fp32'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
status=read(D/'status.json')
assert status['state']=='complete' and status['source_unchanged'], status
T=read(D/'torch/training.json'); P=read(D/'paddle/training.json')
assert T['completed_epochs']==P['completed_epochs']==2
assert len(T['rows'])==len(P['rows'])==44
assert T['initial_hash']==P['initial_hash']
assert T['mask_sha256']==P['mask_sha256'] and T['mask_calls']==P['mask_calls']
assert read(D/'sources_before.json')==read(D/'sources_after.json')
assert read(D/'torch/train_initial.json')['compiler']==read(D/'paddle/train_initial.json')['compiler']=='none'
assert read(D/'torch/train_initial.json')['precision']=='default'
assert read(D/'paddle/train_initial.json')['precision']=='fp32_control'
def diff(a,b): return dict(torch=a,paddle=b,absolute_diff=abs(a-b),relative_percent=100*abs(a-b)/max(abs(a),1e-30))
rows=[]
for i,(a,b) in enumerate(zip(T['rows'],P['rows']),1):
 assert a['step']==b['step']==i and a['epoch']==b['epoch']
 assert a['samples']==b['samples'] and a['lr']==b['lr']
 assert math.isfinite(a['loss']) and math.isfinite(b['loss'])
 rows.append(dict(epoch=a['epoch'],step=i,samples=a['samples'],lr=a['lr'],torch_loss=a['loss'],paddle_loss=b['loss'],absolute_diff=abs(a['loss']-b['loss']),relative_percent=100*abs(a['loss']-b['loss'])/abs(a['loss'])))
with (D/'training_loss_comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
epochs=[];eval_rows=[]
for e in [1,2]:
 er=[r for r in rows if r['epoch']==e]
 assert len(er)==22 and sum(r['samples'] for r in er)==700
 t=read(D/f'torch/epoch{e}_training.json');p=read(D/f'paddle/epoch{e}_training.json')
 assert np.isclose(t['mean_loss'],np.mean([r['torch_loss'] for r in er]),rtol=0,atol=1e-14)
 assert np.isclose(p['mean_loss'],np.mean([r['paddle_loss'] for r in er]),rtol=0,atol=1e-14)
 te=read(D/f'torch/epoch{e}_eval.json');pe=read(D/f'paddle/epoch{e}_eval.json')
 assert te['count']==pe['count']==189 and not te['amp'] and not pe['amp']
 for x in [te,pe]:
  assert np.isclose(x['mean_sample_mse'],np.mean([s['loss'] for s in x['samples']]),rtol=0,atol=1e-14)
 for a,b in zip(te['samples'],pe['samples']):
  assert a['index']==b['index'] and a['points']==b['points']
  eval_rows.append(dict(epoch=e,index=a['index'],torch_loss=a['loss'],paddle_loss=b['loss'],absolute_diff=abs(a['loss']-b['loss'])))
 epochs.append(dict(epoch=e,updates=22,samples=700,training_loss=diff(t['mean_loss'],p['mean_loss']),test_mean_sample_mse=diff(te['mean_sample_mse'],pe['mean_sample_mse']),max_step_loss_abs_diff=max(r['absolute_diff'] for r in er)))
with (D/'test_loss_comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(eval_rows[0]));w.writeheader();w.writerows(eval_rows)
with np.load(D/'torch/trained_weights.npz') as t, np.load(D/'paddle/trained_weights.npz') as p:
 assert set(t.files)==set(p.files)
 ss=rr=0.;ma=0.
 for k in t.files:
  a=t[k].astype(np.float64);b=p[k].astype(np.float64);d=a-b
  ss+=np.sum(d*d);rr+=np.sum(a*a);ma=max(ma,float(np.max(np.abs(d))))
 weight=dict(items=len(t.files),max_absolute_diff=ma,global_relative_l2=float(np.sqrt(ss/rr)))
result=dict(precision='pure FP32, autocast disabled, TF32 disabled, CINN disabled',epochs=epochs,updates=44,initial_state_identical=True,drop_path_masks_identical=True,mask_calls=T['mask_calls'],max_step_loss_abs_diff=max(r['absolute_diff'] for r in rows),mean_step_loss_abs_diff=float(np.mean([r['absolute_diff'] for r in rows])),steps_above_diagnostic_1e4=sum(r['absolute_diff']>1e-4 for r in rows),final_weights=weight,source_unchanged=True,scope='Independent alignment loop, not full project CLI. Paddle FP32 is a process-local attention control; default production source is unchanged. Two epochs do not establish final convergence. No backward numeric tolerance was specified by the acceptance screenshot.')
(D/'comparison.json').write_text(json.dumps(result,indent=2))
lines=['# UPT 纯 FP32 两轮反向对齐补充验证','', '日期：2026-11-26。单卡 A100-SXM4-80GB，不开 CINN、AMP 或 TF32。', '', '**已完成 PyTorch 与 Paddle 各 2 个完整 epoch，共 44 次更新；每轮 700 个训练样本，每轮结束评估全部 189 个测试样本。**', '', '| 项目 | PyTorch | Paddle | 相对差 |','| --- | --- | --- | --- |']
for e in epochs:
 for key,label in [('training_loss','平均训练 loss'),('test_mean_sample_mse','测试集平均 MSE')]:
  x=e[key];lines.append(f"| 第 {e['epoch']} 轮{label} | {x['torch']:.12g} | {x['paddle']:.12g} | {x['relative_percent']:.8g}% |")
lines += ['',f"44 次更新逐步 loss 最大绝对差：**{result['max_step_loss_abs_diff']:.12g}**；平均绝对差：**{result['mean_step_loss_abs_diff']:.12g}**。超过诊断阈值 1e-4 的步数：**{result['steps_above_diagnostic_1e4']}/44**。",'',f"共享初始化 SHA 一致；DropPath 随机掩码摘要一致（{T['mask_calls']} 次调用）；8 个相关工程文件前后 SHA 一致。",'', 'microbatch16 的首次尝试中，Paddle FP32 math attention 反向显存不足。正式结果统一将两边改为 microbatch8 重跑，梯度累积保持 effective batch32；失败日志保留在 failed_micro16。', '', '## 方法与结论边界','', '- 使用上一轮相同的原版 Torch 核心模型、共享随机初始化、统一数据和顺序、AdamW 参数及 warmup。effective batch32、microbatch8、最后一批28，每轮22次更新，DropPath0.2，随机取样同步。','- Torch 不启用 autocast；Paddle 使用已有 fp32_control：仅在本次进程内阻止注意力中的强制 BF16 转换，选择 FP32 math SDPA。没有修改工程模型源码，也没有把该控制路径集成到默认 CLI。','- 这是原生优化器下的独立对齐训练循环，不是两边完整工程训练 CLI 的回归；沿用原始数据归一化压力 MSE 指标。','- 验收截图未规定反向 loss 的数值容差；1e-4 仅作为额外诊断值，报告保留完整逐步数据。数值接近不等于逐位一致。','- 两轮结果证明早期训练数值情况，不代表最终收敛精度已验收。此前默认 BF16 路径的测试结果仍适用，本次不覆盖默认路径或 CINN 性能。','', '## 复现与证据','', '- 同一实验目录运行 `python run_fp32_training.py`，完成后 `python package_fp32_training.py`。需要原服务器保留的共享数据和权重。','- `comparison.json`：汇总；两个 comparison.csv：44步训练及两轮189样本测试逐项对比。','- `torch/`、`paddle/`：训练、逐轮评估、初始化、优化器分组、预测与原始运行日志。','- `sources_before.json`、`sources_after.json`：源码未变校验。','- 压缩包不含完整权重、数据或梯度数组；这些保留在服务器。']
(D/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
files=[p for p in D.rglob('*') if p.is_file() and p.name not in ['trained_weights.npz','manifest.json']]
extra=['run_fp32_training.py','package_fp32_training.py','alignment_worker.py','hp.json','data_manifest.json','provenance.json','torch_environment.json','paddle_environment.json','run_fp32_training.log']
entries={str(p.relative_to(O)):p for p in files}
for f in extra:
 p=O/f
 if p.exists():entries[f]=p
manifest={n:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n,p in sorted(entries.items())}
(D/'manifest.json').write_text(json.dumps(manifest,indent=2))
zpath=O/'fp32_training_results.zip'
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
 for n,p in sorted(entries.items()):z.write(p,n)
 z.write(D/'manifest.json','training_fp32/manifest.json')
sha=hashlib.sha256(zpath.read_bytes()).hexdigest()
(O/'fp32_training_results.zip.sha256').write_text(sha+'  fp32_training_results.zip\n')
print(json.dumps(result,indent=2));print('ARCHIVE',zpath.stat().st_size,sha,len(manifest))

