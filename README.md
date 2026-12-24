# Voice Demos Collection (8765 / 8766 / 8767)

本仓库汇总了此前分散在不同开发会话中的 3 套**相互独立、非迭代关系**的语音与变声实验代码，按方向与端口分类存放：

| 目录 | 端口 | 定位与特点 | 核心技术栈 |
| :--- | :--- | :--- | :--- |
| `01-rp-voice-demo-8765/` | `:8765` | **艾泽拉斯声魂工坊（AI RP 演音 + CoreS3 屏幕互动）**<br>围绕角色卡（TRP3）、情绪导演、MiniMax / ElevenLabs / Gemini 演音、多形态（鱼人/德鲁伊/克林贡等）与 M5Stack CoreS3 圆形按住说话（PTT）终端。 | FastAPI, Gemini, MiniMax HD, ElevenLabs, ESP-IDF (CoreS3 LVGL) |
| `02-rp-voice-proxy-8766/` | `:8766` | **低延迟 TRPG / RP 语音代理**<br>聚焦低延迟端到端语音代理、性别锁定捏声工作台（Voice Design + 声纹融合）、Silero VAD 与 CoreS3 硬件桥接。 | FastAPI, Silero VAD, ElevenLabs, MiniMax, ESP-IDF (CoreS3) |
| `03-local-vc-bench-8767/` | `:8767` | **本地实时变声实验台（纯 DSP + RVC 实验）**<br>完全本地运行的实时麦克风 DSP 变声（CLI & Web 控制台）及 RVC 训练集准备、Colab 训练与 Web 推理脚本。 | Python, SoundDevice/DSP, RVC (`Applio` / `seed-vc` 需按需本地拉取) |

## 安全与体积说明

- 所有 API 密钥（`.env`）、Python 虚拟环境（`.venv`）、ESP-IDF 编译产物（`build/`、`managed_components/`）、本地测试干声与大模型权重均已排除，仅保留源码与 `.env.example`。
- 各子目录可独立配置 `.env` 并启动，互不依赖。
