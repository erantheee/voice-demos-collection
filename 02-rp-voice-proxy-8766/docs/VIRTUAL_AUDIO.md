# Routing RP Voice Proxy Into Discord / OBS / Games

RP Voice Proxy plays the transformed character voice through your browser's selected **Output Device** (via Web Audio `setSinkId`). To send that audio into Discord, YY, OBS, or in-game voice chat, route the browser output into a **virtual audio cable**.

---

## macOS (BlackHole 2ch — Free & Open Source)

1. Install BlackHole 2ch:
   ```bash
   brew install blackhole-2ch
   ```
   *(Or download the installer from https://existential.audio/blackhole/)*
2. Open **RP Voice Proxy** in Chrome / Edge / Arc:
   - **Input**: Your real microphone (USB mic / headset / MacBook mic).
   - **Output**: Select **BlackHole 2ch** (or create a Multi-Output Device in *Audio MIDI Setup* if you also want to hear yourself in headphones).
3. Open **Discord → Settings → Voice & Video**:
   - **Input Device**: Select **BlackHole 2ch**.
   - **Tip**: Turn off Discord's *Echo Cancellation* and *Krisp Noise Suppression* if you use creature sounds (cat hisses / growls), otherwise Discord may filter them out as background noise.

---

## Linux (PipeWire / PulseAudio — Built-in)

Most modern Linux distros (Ubuntu 22.10+, Fedora, Arch) use **PipeWire** with `pactl` compatibility:

1. Create a virtual sink + virtual mic source:
   ```bash
   pactl load-module module-null-sink sink_name=RPVoiceSink sink_properties=device.description=RPVoiceProxy_Out
   ```
2. Open **RP Voice Proxy** in Chromium / Chrome:
   - **Input**: Your real microphone.
   - **Output**: Select **RPVoiceProxy_Out** (or route the browser tab's playback stream to `RPVoiceProxy_Out` via `pavucontrol`).
3. Open **Discord / OBS**:
   - **Input Device**: Select **Monitor of RPVoiceProxy_Out**.
4. To remove the virtual sink later:
   ```bash
   pactl unload-module module-null-sink
   ```
