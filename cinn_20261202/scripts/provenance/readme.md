# 证据校验

- `local_verification.json`：从两份原始500-step训练日志和CSV核对记录数量、有限loss及统计；整理后的collector重算结果与原报告一致，训练YAML除name外一致。
- `source_ast_equivalence.json`：新测试目录的7个模型源码与历史服务器源码计算AST相同；导入按单项归一化比较，以允许Ruff拆分和排序。
- `environment.json`：2026-12-02新服务器Python、依赖版本和GPU信息。
- `download_verification.json`、`download_manifest.json`：原服务器验证下载包的SHA256和其原始成员路径；不作为本上传目录的路径清单。
- 本上传包完整路径和SHA256以根目录 `manifest.json` 为准；执行 `python scripts/verify_bundle.py` 可复核。

2026-12-02训练短测在 `scripts/validation_20261202/train/`；推理正式复测在 `scripts/infer_log/validation_20261202/`。训练性能和400–500step loss仍来自2026-11-26的完整500-step对照。没有用短测替代收敛验收，也没有把BF16结果标为纯FP32。
