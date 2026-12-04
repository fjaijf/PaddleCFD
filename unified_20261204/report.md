# UPT 统一入口优化配置验证（2026-12-04）

实际调用原有 `test/cinn/run_cinn_test.py`，调用更新后的 `test/cinn/cases/upt.py`；没有修改统一入口。A100-SXM4-80GB、Paddle 3.0.0，完整 UPT 164,298,049 参数，batch size 16、每车 3586 点、32³ SDF。固定合成输入及初始权重复用此前测试文件并检查 SHA256，两种模式独立串行运行。参数和输入 FP32、注意力内部仍为 BF16，Adam lr=5e-4、DropPath=0，不做梯度累积、trainer autocast 或真实数据加载。

## 本次配置

- 保留完整图编译 `FULL_GRAPH=True` 和预生成密集索引。
- 在 case 构建模型前设置 `FLAGS_conv_workspace_size_limit`：CUDA 默认 4096 MB，两种模式一致；环境变量可以覆盖。由于统一 worker 先导入 Paddle，再导入 case，使用 `paddle.set_flags` 更新实际运行时值。
- 默认值、显式覆盖 512 MB、CPU 跳过配置均通过独立检查。
- 统一入口启动环境没有设置工作区变量；两份 worker 日志均确认 case 设置为 4096 MB。
- 本次仅修改 case 的配置逻辑及 UPT README，三个模型实现文件沿用前一轮已保存的改动。

## 实测

每种模式推理、训练各 605 次，前 5 次只排除计时，训练仍执行参数更新；稳态统计 600 次。训练精度窗口 400–500 为原始更新编号，包含 101 个值。使用统一脚本默认阈值，没有修改学习率、输入、损失、阈值或窗口。

| 指标 | 动态图 | CINN | 性能提升 |
|---|---:|---:|---:|
| 推理 ms | 206.222 | 150.312 | 37.20% |
| 训练 samples/s | 26.276 | 29.622 | 12.73% |
| 训练 ms/update | 608.923 | 540.147 | — |
| 400–500 平均 loss | 0.910015166396 | 0.913693799831 | — |

统一脚本最终状态：**ACC_FAIL**。推理精度：True；最大绝对差 0.000941246748，最大差/动态图峰值 0.001378078915。训练窗口超限 **14/101**，允许 10；最大混合差 0.06178450584，平均混合差 0.004960942977，窗口平均 loss 相对差 0.4042%。两侧全部 605 个 loss 均有限。

性能提升按 动态耗时/CINN耗时−1 计算。为单轮串行对照，编译耗时不计入稳态性能；不能将性能正收益解释为长期训练精度通过。主要速度收益来自允许 cuDNN 选用更大工作区，不能全部归因于三个模型实现改动。这仍为合成负载，不是此前真实 ShapeNetCar + AdamW/BF16/累积更新的 25.51% 训练结果。

## 使用

```bash
python test/cinn/run_cinn_test.py --cases upt --devices 0 --iters 600 --warmup 5 --output-dir output/UPT/cinn_unified
```

显存受限时可在启动前设置 `FLAGS_conv_workspace_size_limit=512`。本次验证使用上述命令另加 `--reuse-inputs` 以沿用此前初始权重和输入；输出目录中的 init.pdparams、batch.npz、batch.json 已提前复制。完整命令、来源、哈希见 remote/run.json、remote/preflight.json。实际 source 快照、增量补丁和相对当前 HEAD 的累计补丁均保存在本目录。未提交、推送或上传 AIStudio。

原始统一 worker 日志见 remote/results/upt/dynamic.log、cinn.log；每步 loss 从其唯一结果 JSON 原样提取至 scripts/train_log/，原始日志保留。verification.json 独立重算精度和吞吐，download_verification.json 核对所有下载文件。
