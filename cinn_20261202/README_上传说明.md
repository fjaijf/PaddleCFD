# UPT CINN 上传文件

GitHub PR：https://github.com/PaddlePaddle/PaddleCFD/pull/146
代码提交：`b8108c6355918c187a9e1724384fe8bf337c2999`
测试脚本目录：`test/cinn/upt/`。

将本包解压后保留相对目录，合并到AIStudio对应UPT项目根目录：

```text
script/readme.md
scripts/train_log/dy.log
scripts/train_log/cinn.log
scripts/infer_log/
scripts/provenance/
scripts/validation_20261202/
manifest.json
```

使用说明从下载PaddleCFD、准备数据到运行训练和推理。原始训练log每份500step，未删改；完整模型未缩层，已有权重使用说明中的模型空间。目录合并时先保留项目中已有同名文件的备份。

历史正式训练稳定吞吐提升15.46%，推理速度提升26.64%；整理入口后2026-12-02正式推理复测速度提升28.37%（各进程平均耗时的中位数，动态图有一轮波动，所有轮次保留）。训练400–500step平均loss为0.1388098862/0.1472491213，相对差6.08%。训练BF16、推理注意力内部BF16，不能标为纯FP32或宣称收敛精度一致。

校验：`python scripts/verify_bundle.py`。

本包是待上传文件；生成本包不表示AIStudio网页已完成上传。
