# UPT CINN evidence, 2026-12-04

Code: fjaijf/PaddleCFD commit `30ba8a8220a3904b2404bd3a362b2505d9ea0c84`, PR PaddlePaddle/PaddleCFD#146.

- `unified_20261204/report.md`: unchanged run_cinn_test.py calls the updated cases/upt.py. A100, synthetic B16, 600 timed + 5 warmup iterations per mode/stage, full graph, convolution workspace 4096 MB set inside the case. Inference speedup 37.20%, training throughput gain 12.73%. Inference accuracy passes; training steps 400–500 have 14/101 outliers (allowed 10), ACC_FAIL.
- `real_data_20261204/report.md`: existing native UPT train.py entry, real ShapeNetCar, BF16 effective B32/micro B16, AdamW, 500 updates. Stable training throughput gain 25.51%; training loss alignment ACC_FAIL (60/101 outliers). This is a different workload and cannot replace the unified synthetic measurement.

Each report includes raw logs, per-step loss, resolved settings and independently recomputed statistics. Source snapshots preserve the actually tested bytes; historical remote snapshots may differ from committed files in line endings/import formatting. Downloaded files were SHA256 verified. No dataset, checkpoints or prediction arrays are included. Torch/Paddle migration checks from earlier commits were not repeated after the latest three implementation optimizations.
