# 🎭 RP Voice Mic — AI 角色扮演变声话筒

> 你只管说大白话，对面听到的是“这个角色本人”在说话：地道台词 + 角色声线 + 配音演员级的语气。

传统变声器（Voicemod / RVC）只换嗓子、不给演技。RP Voice Mic 把 **角色卡（TRP3 风格）+ 世界观 + LLM 台词改写 + 情感 TTS / 变声** 串成一条链路，并用 **M5Stack CoreS3** 作为桌面硬件话筒（屏幕显示会张嘴的角色立绘、按住说话），算力不占用游戏电脑。

首个世界观：《魔兽世界》RP（暗矛巨魔、暗夜精灵德鲁伊/猫德、鱼人、软泥、被遗忘者、地精……），另有克林贡语、艾尔登法环（葛瑞克 / 葛弗雷）等扩展角色。

## ✨ 核心能力

| 能力 | 说明 |
| :--- | :--- |
| 两种玩家模式 | **🛡️ 资深 RP**：不改词、不改语气，只换音色（STS）；**✨ 体验派**：大白话 → 角色台词 + 情绪标签 + `/e` 动作描写 |
| 角色卡 | AI Roll 一张 / 自己写卡 / AI 补全；可选“理想声音描述”；本地永久保存 |
| 声线工坊 | 怪猎/老头环式 Type 试听库；本人声纹变形 / 融合；上传音频一键 IVC 克隆 |
| 非人语言 | 德鲁伊变身自动禁人话；鱼人语（Nerglish）、猫语、软泥、克林贡语（tlhIngan Hol）实时转译 |
| 经典台词快路径 | 命中已知台词直接出，跳过 LLM |
| 世界观约束 | `azeroth_rp_bible.md`：禁现代词/游戏黑话，但不掉书袋 |
| 实时同传 | VAD 自动断句、一边说一边转译，有序播放 |
| CoreS3 硬件话筒 | 全屏角色立绘（闭嘴/张嘴双帧）、端侧抗噪 VAD、屏幕圆形按钮按住说话，输出到 Mac 扬声器 / 蓝牙耳机 |

## 🧱 仓库结构

```text
backend/              FastAPI 后端（http://127.0.0.1:8765）
  main.py             REST + WebSocket 入口
  core/rp_engine.py       台词改写 / 角色卡生成 / 人设动态导演
  core/voice_foundry.py   ElevenLabs / MiniMax / Gemini TTS 多引擎
  core/avatar_foundry.py  角色立绘（双帧）生成与 RGB565 转换
  core/cores3_bridge.py   CoreS3 USB 串口桥接（921600 bps）
  core/quote_matcher.py   经典台词快路径
  data/presets|quotes|lore|preset_sheets
frontend/index.html   单页 Web 控制台
firmware/cores3-rp-terminal/   ESP-IDF 5.4 固件（M5Stack CoreS3 BSP + LVGL）
docs/                 产品、架构、开发日志、路线图
```

## 🚀 快速开始

```bash
# 1. 后端
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 填入 Key
uvicorn backend.main:app --host 127.0.0.1 --port 8765
# 浏览器打开 http://127.0.0.1:8765  （另需本机安装 ffmpeg）

# 2. 固件（可选，需要 ESP-IDF v5.4）
cd firmware/cores3-rp-terminal
idf.py set-target esp32s3 && idf.py build flash -p /dev/cu.usbmodem101
```

不接 CoreS3 时自动退化为 **Mac 麦克风输入 + Mac 扬声器输出** 模式。

## 📚 文档

- [产品定义与市场判断](docs/PRODUCT.md)
- [系统架构](docs/ARCHITECTURE.md)
- [开发日志与踩坑记录](docs/DEVLOG.md)
- [路线图与待办](docs/ROADMAP.md)
- [初版实施计划 v2.1](docs/rp-voice-demo-plan.md)

## ⚠️ 版权与隐私

- 游戏原声（炉石、艾尔登法环等）仅在本地用于声线克隆测试，**不入库**（见 `.gitignore`）。商业化前需替换为授权/原创声线。
- 用户录音、用户角色卡、`.env` 均不入库。
