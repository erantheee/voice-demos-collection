# 04 · Seed-VC Web Console (`:8768`)

基于上游 `https://github.com/Plachtaa/seed-vc` 封装的零样本变声 Web 控制台与性能基准脚本。

- `seedvc_web.py`：Seed-VC 零样本变声 Web UI（默认监听 `http://127.0.0.1:8768`）
- `bench_mps.py`：Apple Silicon MPS 推理延迟基准测试脚本

> 运行时需将上述文件置于本地 `seed-vc` 仓库根目录并安装对应依赖与权重（上游仓库与权重未提交至本仓库）。
