# Voice Demos Collection (8765 ~ 8769)

本仓库汇总了此前分散在不同开发会话中的 5 套**相互独立、非迭代关系**的语音与变声实验代码，按方向与端口分类存放：

| 目录 | 端口 | 定位与特点 | 核心技术栈 |
| :--- | :--- | :--- | :--- |
| `01-rp-voice-demo-8765/` | `:8765` | **艾泽拉斯声魂工坊（AI RP 演音 + CoreS3 屏幕互动）**<br>围绕角色卡（TRP3）、情绪导演、MiniMax / ElevenLabs / Gemini 演音、多形态（鱼人/德鲁伊/克林贡等）与 M5Stack CoreS3 圆形按住说话（PTT）终端。 | FastAPI, Gemini, MiniMax HD, ElevenLabs, ESP-IDF (CoreS3 LVGL) |
| `02-rp-voice-proxy-8766/` | `:8766` | **低延迟 TRPG / RP 语音代理**<br>聚焦低延迟端到端语音代理、性别锁定捏声工作台（Voice Design + 声纹融合）、Silero VAD 与 CoreS3 硬件桥接。 | FastAPI, Silero VAD, ElevenLabs, MiniMax, ESP-IDF (CoreS3) |
| `03-dsp-realtime-vc-8767/` | `:8767` | **纯本地 DSP 实时变声控制台**<br>零云端依赖、极低延迟的本地麦克风实时 DSP 变声（命令行 + Web 控制台）。 | Python, DSP, SoundDevice |
| `04-seedvc-web-8768/` | `:8768` | **Seed-VC 零样本变声 Web 控制台**<br>基于上游 `Plachtaa/seed-vc` 封装的本地零样本参考变声 Web UI 与 Apple Silicon MPS 性能基准脚本。 | Python, PyTorch (MPS), Seed-VC |
| `05-rvc-web-8769/` | `:8769` | **RVC 本地变声 Web 控制台与训练流水线**<br>基于 `Applio` / RVC 的本地实时/离线变声 Web 控制台、训练集切片脚本与 Colab 训练 Notebook。 | Python, RVC (`Applio`), Colab |

## 安全与体积说明

- 所有 API 密钥（`.env`）、Python 虚拟环境（`.venv`）、ESP-IDF 编译产物（`build/`、`managed_components/`）、用户干声、版权音频与大模型权重均已排除，仅保留源码与 `.env.example`。
- 5 个目录相互独立，可按各自 `README.md` 单独配置运行。
