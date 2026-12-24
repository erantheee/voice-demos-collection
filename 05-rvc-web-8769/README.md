# 05 · RVC Web Console & Training Pipeline (`:8769`)

基于 RVC / `Applio` 的本地变声 Web 控制台与训练集准备工具。

- `rvc_web.py`：RVC 变声 Web 控制台（默认监听 `http://127.0.0.1:8769`）
- `prepare_dataset.py`：原始干声切片与训练集预处理脚本
- `RVC_Colab_Train.ipynb`：RVC 模型 Colab 训练 Notebook

> 运行时需在同级目录准备 `Applio` 与训练好的 `.pth` / `.index` 模型权重（权重与数据集未提交至本仓库）。
