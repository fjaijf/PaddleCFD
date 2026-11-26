# UPT 优化与跨框架精度验证记录

日期：2026-11-26。原始测量设备：单卡 NVIDIA A100-SXM4-80GB，Paddle 3.0.0、Torch 2.0.0+cu117。

- `alignment/README.md`：默认路径前向、BF16 两轮训练、优化前后回归。
- `alignment/training_fp32/README.md`：纯 FP32 两轮训练、测试集 metric 和完整逐步 loss。
- `layout_and_mask/`：固定/变长布局、梯度及注意力 padding 修复的检查结果。
- `source_validation.json`：最终 PR 文件与历史测量源码的计算 AST、导入集合及哈希核对。最终文件应用了仓库格式规则，计算逻辑未变。
- `candidate_validation/`：最终 PR 核心模块的全量前向和 batch16 梯度复核。

这里的精度验证全程不开 CINN，原版 Torch 源码固定为 ml-jku/UPT 提交 `f148ef187973ef4958e8a5324c6692dd2582ad97`。默认 Paddle 注意力包含原有的强制 BF16 转换；纯 FP32 结果使用测试进程内的对照控制，未修改生产默认精度。前向是同一已有 Paddle 检查点映射到 Torch 后比较；训练则从共同的 Torch 随机初始化开始，使用两个框架的原生 AdamW 独立训练。

两轮训练属于独立对齐循环，不是完整训练 CLI 回归，也不证明最终收敛指标已完成验收。`metric` 为逐样本归一化压力 MSE 的均值；相对差按 `abs(Paddle-Torch)/abs(Torch)*100%` 计算。

重放脚本保留原测量入口与目录布局：需要将相应文件放在 PaddleCFD 的 `output/UPT/torch_alignment/20261126/` 下，并准备报告中相同的原版源码、依赖、ShapeNetCar 数据、共同权重和导出的 canonical NPZ。此证据分支本身不是可以直接启动训练的完整模型仓库；不包含数据、权重及大型预测/梯度数组。

所有文件的 SHA-256 记录在 `manifest.json`。日志包括失败及重跑记录，不混用不同 microbatch 或精度的结果。
