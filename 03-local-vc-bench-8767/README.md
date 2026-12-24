# 03 · Local VC Bench (`:8767`)

本地实时变声实验代码集合（无云端 API 依赖的纯本地 DSP 实时变声 + RVC 训练/推理工具）。

## 文件说明

- `dsp_live.py`：本地低延迟麦克风实时 DSP 变声命令行工具
- `dsp_web.py`：本地实时变声 Web 控制台（默认监听 `http://127.0.0.1:8767`）
- `启动实时变声.command`：macOS 双击快捷启动脚本
- `rvc-lab/rvc_web.py`：RVC 本地变声 Web 调试台
- `rvc-lab/prepare_dataset.py`：RVC 干声训练集切片与预处理脚本
- `rvc-lab/RVC_Colab_Train.ipynb`：RVC 模型 Colab 训练 Notebook

## 外部依赖说明

为保持仓库轻量，第三方推理框架与大模型权重未提交进 Git；如需运行 RVC / Seed-VC 推理，请在本地拉取：
- `rvc-lab/Applio`（RVC 推理与训练框架）
- `seed-vc`（上游仓库 `https://github.com/Plachtaa/seed-vc`）
