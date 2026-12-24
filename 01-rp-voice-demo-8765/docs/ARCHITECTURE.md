# 系统架构

## 1. 总览

```mermaid
flowchart LR
    subgraph HW["M5Stack CoreS3 (ESP32-S3)"]
        MIC["ES7210 麦克风<br/>16kHz PCM"] --> VAD["端侧抗噪 VAD<br/>带通 + ZCR + 峰值因数"]
        BTN["屏幕圆形按钮<br/>按住说话"] --> VAD
        LCD["320x240 全屏立绘<br/>闭嘴 / 张嘴双帧"]
    end
    subgraph MAC["Mac 后端 (FastAPI :8765)"]
        BR["cores3_bridge<br/>USB 串口 921600"]
        ENG["rp_engine<br/>转写 + 情绪 + 台词改写"]
        QM["quote_matcher<br/>经典台词快路径"]
        VF["voice_foundry<br/>多 TTS / STS 引擎"]
        AV["avatar_foundry<br/>立绘生成 + RGB565"]
    end
    WEB["Web 控制台<br/>frontend/index.html"]
    OUT["Mac 扬声器 / 蓝牙耳机"]

    VAD -- "PCM 帧" --> BR --> ENG
    ENG --> QM
    ENG --> VF --> WEB --> OUT
    AV -- "立绘 / 口型状态" --> BR --> LCD
    WEB <-- "REST / WebSocket" --> MAC
```

## 2. 语音管线

1. **输入**：CoreS3 按住说话（PTT，最长 60 s，1.3 s 静音看门狗兜底）/ 实时同传（VAD 断句）/ Mac 浏览器麦克风 / 打字。
2. **理解 + 改写**（`rp_engine.py`，Gemini）：一次调用完成转写、情绪识别、台词改写、情绪标签、`/e` 动作、人设动态导演指令。实时链路用精简 schema。
3. **语言规则分流**：`human_speech` / `non_human_strict`（猫德、软泥）/ 生物配音（鱼人）/ 克林贡语。
4. **发声**（`voice_foundry.py`）：

| 引擎 key | 链路 | 用途 |
| :--- | :--- | :--- |
| `minimax_cn` | MiniMax `speech-2.6-hd` | **当前默认**，中文零洋腔、情感饱满 |
| `elevenlabs` | `eleven_v3` + audio tags | 英文 / 克隆声线；中文需 `language_code="zh"` |
| `elevenlabs_fast` | `eleven_flash_v2_5` | 低延迟，但不认 `[tags]`（自动剥离） |
| `gemini_direct` | `gemini-3.8-flash(-lite)-tts` | 自然语言导演中文表演 |
| `dual_sts` | Gemini TTS 演 → ElevenLabs STS 套嗓 | 最炸裂，但二次编码会劣化中文，耗时高 |

5. **后处理**：可选 ffmpeg 大殿混响。

## 3. 主要接口

| 分组 | 接口 |
| :--- | :--- |
| 角色卡 | `GET /api/presets`、`POST /api/card/generate`、`POST /api/card/complete`、`POST /api/cards/save`、`DELETE /api/cards/{id}` |
| 声线 | `GET /api/voices`、`POST /api/voice/design`、`/save`、`/upload-sample`、`/clone-upload`、`GET /api/voice/minimax-preview` |
| 演出 | `POST /api/rp/perform`（单句精演）、`POST /api/rp/live-chunk`（实时同传） |
| 立绘 | `POST /api/avatar/generate` |
| 硬件 | `POST /api/hardware/{sync-card,state,vad,live,ptt/start,ptt/stop}`、`GET /api/hardware/status`、`WS /ws/hardware` |

## 4. 外部服务

| 服务 | 作用 | 环境变量 |
| :--- | :--- | :--- |
| Gemini | LLM、ASR、TTS | `GEMINI_API_KEY` |
| ElevenLabs | Voice Design、IVC、STS、SFX | `ELEVENLABS_API_KEY`（Starter 套餐限 10 个自定义声线） |
| MiniMax | 中文情感 TTS | `MINIMAX_API_KEY` |
| 火山方舟 Seedream | 角色立绘 | `ARK_API_KEY` |
| DeepSeek | 备选 LLM | `DEEPSEEK_API_KEY` |

## 5. 硬件演进

- **现在**：CoreS3 = 麦克风 + 屏幕 + 按钮，算力在 Mac / 云端。
- **下一步**：Khadas 等 Linux 板（ALSA 采集 + USB Audio Gadget 免驱声卡 + GPIO 按键），端侧跑快路径与轻量 TTS，复杂改写走 Wi-Fi 上云。音频 IO 已在 `backend/audio/adapter.py` 抽象。
- **量产形态**：桌面 AI 音频盒 / 超级 Dongle（参考 BK7259 类音频 + Wi-Fi + 屏驱芯片）。
