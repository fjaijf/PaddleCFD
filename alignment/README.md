# UPT PyTorch / Paddle 动态图精度对齐实测

日期：2026-11-26。设备：单卡 NVIDIA A100-SXM4-80GB。全程不开 CINN。原工程模型源码未修改，7 个优化文件与此前保存版本的 SHA-256 全部一致。

## 结果

| 项目 | 实测 | 解释 |
| --- | --- | --- |
| 默认前向，189 个测试样本 | 最大 loss 绝对差 0.0003507733345；平均绝对差 6.766057519e-05 | 44/189 个样本超过严格的 1e-4 阈值 |
| 纯 FP32 前向控制 | 最大 loss 差 3.576278687e-07 | 189/189 个样本均小于 1e-4；测试进程内取消注意力强制 BF16，并选择 FP32 math SDPA |
| 第 1 轮训练 loss（更新均值） | Torch 1.0037644887；Paddle 1.0036365163 | 相对差 0.012749% |
| 第 2 轮训练 loss（更新均值） | Torch 0.7291168923；Paddle 0.7289578063 | 相对差 0.021819% |
| 44 次更新 loss 的逐步差异 | 最大绝对差 0.0005756616592；平均绝对差 0.000223840986 | BF16 原生 autocast，不宣称逐位相等 |
| 第 1 轮后测试集平均 MSE | Torch 0.8704909222；Paddle 0.8700716686 | 相对差 0.048163% |
| 第 2 轮后测试集平均 MSE | Torch 0.5694205753；Paddle 0.5695263595 | 相对差 0.018578%，小于相对 0.2% |

截图对前向要求写的是“1e-4 量级”。本报告额外采用更严格的逐样本绝对差 <=1e-4 检查；默认路径未全部满足这一严格阈值，不能把它表述为明确违反所有可能的“量级”口径。截图没有规定反向 loss 的具体数值容差，因此报告实测差异，不自行宣告这一项已获验收。

## 本次优化是否引入精度变化

优化前保存源码与当前源码在相同检查点、相同输入下回放。完整 189 个测试样本输出最大差：0.0，逐位一致：True。

batch16 的 loss/参数梯度回归：{"legacy_loss": 0.563016951084137, "optimized_loss": 0.563016951084137, "absolute_difference": 0.0}；梯度：{"parameters": 265, "max_absolute_diff": 1.234002411365509e-08, "global_relative_l2": 3.232938011083518e-07, "all_parameters_bitwise_equal": false}。

这一结论覆盖当前固定点数 ShapeNetCar 数据；变长 padding 场景的 mask 修复会有意改变原先错误的计算，不能推广为所有输入行为完全不变。

## 方法和边界

- PyTorch 官方 UPT 源码归档提交：f148ef187973ef4958e8a5324c6692dd2582ad97；依赖 KappaModules 0.1.87。Torch 2.0.0+cu117，Paddle 3.0.0。完整依赖版本见各 environment.json。
- 前向使用已有 Paddle 检查点 `stage1/woo6a86d/best_model.loss.test.total`，将同一份权重映射到原始 PyTorch 架构。267 个参数/缓冲项严格匹配，Linear 权重按模块类型转置（包含方阵）。这不是独立训练出的原版 Torch 最终检查点。
- 原工程的 FP32 输入会在注意力模块内被强制转为 BF16。因此“默认前向”并非两端纯 FP32。正式对齐均禁用 TF32；早期 probe 文件是在正式统一 TF32 设置之前运行，仅保留作排障记录，不与正式前向数值混用。
- 纯 FP32 控制仅在独立 worker 内临时拦截注意力中的 FP32->BF16 cast，选择 FP32 math attention。工程文件没有改变；这条诊断路径尚未集成到默认 CLI，也没有据此重测 CINN 性能。
- 两轮训练从 PyTorch 种子 0 生成的一份共享随机初始化开始，两边加载后规范化状态 SHA-256 一致。每轮覆盖 700 个样本，effective batch32、microbatch16，最后一批28，不丢样本；每轮22次更新，共44次。
- 使用独立对齐循环和两边原生 AdamW：lr基础值5e-4、betas0.9/0.999、eps1e-8、wd0.05，bias/norm/query/type_token 不衰减；共同50轮线性 warmup，前44步lr完全一致。该循环不是两个项目的完整训练 CLI 回归。
- 数据顺序固定；仅把 DropPath 的随机取样换为共同 NumPy 取样，未关闭 DropPath、未改 drop_path_rate0.2。两边 2112 次取样的摘要一致。BF16 autocast 使用框架原生默认规则，具体算子实现仍可能不同。
- 用原始 Torch 预处理函数体对两份原始样本复核：pressure 和 mesh 坐标完全一致；SDF 拼接坐标最大差2.98e-8。所有模型对比均使用同一份 canonical 输入，排除输入差异；这不是889个原始样本的独立双框架预处理全量验收。
- metric 使用原 UPT offline_loss_callback 对应的逐样本归一化压力 MSE 均值。报告同时给出绝对差和相对差，0.2% 暂按相对差解释。
- **两轮训练只能证明早期训练对齐，不能证明最终收敛精度对齐。** 原版配置为1000轮；本次没有运行两个框架各1000轮，也没有独立的原版最终收敛 Torch 检查点，因此第三项的最终训练精度验收尚不能正式完成。
- Paddle 初次训练因对齐脚本直接调用旧 train(mode) 接口报错，发生在训练计算前。修正为 Paddle Layer 原生训练模式切换后补跑完成。失败日志及成功补跑日志均保留。

## 复现入口

在同一服务器、相同工程目录中：

```bash
ROOT=/root/baidu_98_CFD/PaddleCFD
OUT=$ROOT/output/UPT/torch_alignment/20261126
# export_paddle.py 导出检查点和配置；export_data.py 导出共同数据。
# run_suite.py 顺序运行前向/梯度/两轮训练；run_followup.py 包含成功的 Paddle 补跑和旧源码回归。
# alignment_worker.py --backend torch/paddle --task eval/grad/train 支持分项复测。
# precision=fp32_control 是进程内诊断，不修改默认代码。
```

## 证据文件

- comparison.json / extra_comparison.json：正式数值与回归结果。
- forward_loss_comparison.csv：189 样本前向逐项结果。
- training_loss_comparison.csv：44 次训练更新逐项结果。
- forward/、fp32_control/：前向和梯度摘要、预测数组。
- training_bf16/：每轮训练与测试结果、预测、优化器分组、初始化摘要。
- *.log：完整运行日志，含失败记录。
- model_sources/、legacy_sources/、upstream.zip：本次相关源码及原版归档。
- provenance.json / final_source_check.json / data_manifest.json：权重、源码、数据来源与校验。

日志包不包含约657MB一份的权重数组、全量数据和完整梯度数组；这些在服务器实验目录中保留。压缩包中的 manifest.json 对每个交付文件记录 SHA-256。
