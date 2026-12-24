#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "esp_err.h"
#include "bsp/esp-bsp.h"
#include "bsp/display.h"
#include "driver/i2s_std.h"
#include "driver/usb_serial_jtag.h"
#include "esp_codec_dev.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "lvgl.h"

namespace {

constexpr uint8_t kMagic0 = 0xAA;
constexpr uint8_t kMagic1 = 0x55;

// CoreS3 -> Mac
constexpr uint8_t kPktHello = 0x01;
constexpr uint8_t kPktTelemetry = 0x02;
constexpr uint8_t kPktAudioStart = 0x03;
constexpr uint8_t kPktAudioPcm = 0x04;
constexpr uint8_t kPktAudioEnd = 0x05;
constexpr uint8_t kPktTouch = 0x06;

// Mac -> CoreS3
constexpr uint8_t kPktPing = 0x10;
constexpr uint8_t kPktSetMeta = 0x11;
constexpr uint8_t kPktImgBegin = 0x12;
constexpr uint8_t kPktImgChunk = 0x13;
constexpr uint8_t kPktImgEnd = 0x14;
constexpr uint8_t kPktSetState = 0x15;
constexpr uint8_t kPktSetVad = 0x16;
constexpr uint8_t kPktSetPtt = 0x17;

constexpr uint8_t kStateIdle = 0;
constexpr uint8_t kStateUserSpeaking = 1;
constexpr uint8_t kStateThinking = 2;
constexpr uint8_t kStateAvatarSpeaking = 3;

constexpr int kAvatarW = 320;
constexpr int kAvatarH = 240;
constexpr size_t kAvatarBytes = static_cast<size_t>(kAvatarW) * kAvatarH * 2;

constexpr uint32_t kSampleRate = 48000;
constexpr size_t kFrameSamples = 480;  // 10 ms @ 48kHz (matches RNNoise 480-sample native frame)
constexpr size_t kPreRollFrames = 12;  // 120 ms pre-roll

// Shared state
SemaphoreHandle_t g_tx_mutex = nullptr;
uint8_t* g_avatar_buf[2] = {nullptr, nullptr};
lv_image_dsc_t g_avatar_dsc[2] = {};
std::atomic<bool> g_avatar_ready[2] = {false, false};
std::atomic<bool> g_avatar_dirty{false};

std::atomic<uint8_t> g_host_state{kStateIdle};
std::atomic<uint8_t> g_host_mouth_level{0};
std::atomic<bool> g_host_connected{false};
std::atomic<bool> g_mic_muted{false};
// Hold-to-Talk (PTT): mic ONLY opens and streams audio while user holds the circular button (or host PTT)
std::atomic<bool> g_hw_ptt_held{false};
std::atomic<bool> g_host_ptt_held{false};
// VAD sensitivity kept for protocol compatibility
std::atomic<uint8_t> g_vad_mode{0};

std::atomic<bool> g_vad_active{false};
std::atomic<bool> g_mouth_open{false};
std::atomic<uint16_t> g_audio_level{0};
std::atomic<uint16_t> g_noise_floor{180};

char g_meta_name[32] = "AZEROTH RP";
char g_meta_form[32] = "WAITING HOST";
std::atomic<bool> g_meta_dirty{false};
SemaphoreHandle_t g_meta_mutex = nullptr;

// LVGL UI handles
lv_obj_t* g_conn_dot = nullptr;
lv_obj_t* g_avatar_frame = nullptr;
lv_obj_t* g_avatar_img = nullptr;
lv_obj_t* g_fallback_face = nullptr;
lv_obj_t* g_fallback_mouth = nullptr;
lv_obj_t* g_lbl_name = nullptr;
lv_obj_t* g_lbl_form = nullptr;
lv_obj_t* g_badge_box = nullptr;
lv_obj_t* g_badge_lbl = nullptr;
lv_obj_t* g_level_bar = nullptr;
lv_obj_t* g_btn_ptt = nullptr;
lv_obj_t* g_btn_ptt_lbl = nullptr;

void send_frame(uint8_t pkt_type, const void* payload, uint16_t len) {
    if (g_tx_mutex == nullptr) return;
    if (xSemaphoreTake(g_tx_mutex, pdMS_TO_TICKS(20)) != pdTRUE) return;
    uint8_t hdr[5] = {
        kMagic0,
        kMagic1,
        pkt_type,
        static_cast<uint8_t>(len & 0xFF),
        static_cast<uint8_t>((len >> 8) & 0xFF),
    };
    usb_serial_jtag_write_bytes(hdr, sizeof(hdr), pdMS_TO_TICKS(15));
    if (len > 0 && payload != nullptr) {
        const auto* ptr = static_cast<const uint8_t*>(payload);
        size_t sent = 0;
        while (sent < len) {
            int n = usb_serial_jtag_write_bytes(ptr + sent, len - sent, pdMS_TO_TICKS(15));
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
    }
    xSemaphoreGive(g_tx_mutex);
}

void send_hello() {
    const char* msg = "{\"fw\":\"cores3-rp-v4-48k\",\"w\":320,\"h\":240,\"sr\":48000,\"avatar_w\":320,\"avatar_h\":240}";
    send_frame(kPktHello, msg, static_cast<uint16_t>(std::strlen(msg)));
}

void ptt_btn_cb(lv_event_t* e) {
    lv_event_code_t code = lv_event_get_code(e);
    if (code == LV_EVENT_PRESSED) {
        g_hw_ptt_held.store(true);
        uint8_t act = 3;  // PTT pressed
        send_frame(kPktTouch, &act, 1);
    } else if (code == LV_EVENT_RELEASED || code == LV_EVENT_PRESS_LOST) {
        g_hw_ptt_held.store(false);
        uint8_t act = 4;  // PTT released
        send_frame(kPktTouch, &act, 1);
    }
}

void avatar_click_cb(lv_event_t* /*e*/) {
    uint8_t act = 2;  // next form / ping
    send_frame(kPktTouch, &act, 1);
}

void init_ui() {
    lv_obj_t* scr = lv_screen_active();
    lv_obj_set_style_bg_color(scr, lv_color_hex(0x0A0E17), 0);
    lv_obj_set_style_bg_opa(scr, LV_OPA_COVER, 0);
    lv_obj_clear_flag(scr, LV_OBJ_FLAG_SCROLLABLE);

    // FULL-SCREEN 320x240 Avatar Container
    g_avatar_frame = lv_obj_create(scr);
    lv_obj_set_pos(g_avatar_frame, 0, 0);
    lv_obj_set_size(g_avatar_frame, kAvatarW, kAvatarH);
    lv_obj_set_style_radius(g_avatar_frame, 0, 0);
    lv_obj_set_style_bg_color(g_avatar_frame, lv_color_hex(0x0B1018), 0);
    lv_obj_set_style_border_color(g_avatar_frame, lv_color_hex(0x1E293B), 0);
    lv_obj_set_style_border_width(g_avatar_frame, 2, 0);
    lv_obj_set_style_pad_all(g_avatar_frame, 0, 0);
    lv_obj_clear_flag(g_avatar_frame, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_add_event_cb(g_avatar_frame, avatar_click_cb, LV_EVENT_CLICKED, nullptr);

    // Cute full-screen fallback animated face before host pushes character avatar
    g_fallback_face = lv_obj_create(g_avatar_frame);
    lv_obj_set_size(g_fallback_face, 164, 164);
    lv_obj_center(g_fallback_face);
    lv_obj_set_style_radius(g_fallback_face, LV_RADIUS_CIRCLE, 0);
    lv_obj_set_style_bg_color(g_fallback_face, lv_color_hex(0x1E293B), 0);
    lv_obj_set_style_border_color(g_fallback_face, lv_color_hex(0x38BDF8), 0);
    lv_obj_set_style_border_width(g_fallback_face, 3, 0);
    lv_obj_clear_flag(g_fallback_face, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_clear_flag(g_fallback_face, LV_OBJ_FLAG_CLICKABLE);

    lv_obj_t* eye_l = lv_obj_create(g_fallback_face);
    lv_obj_set_size(eye_l, 20, 26);
    lv_obj_set_pos(eye_l, 38, 42);
    lv_obj_set_style_radius(eye_l, LV_RADIUS_CIRCLE, 0);
    lv_obj_set_style_bg_color(eye_l, lv_color_hex(0x38BDF8), 0);
    lv_obj_set_style_border_width(eye_l, 0, 0);

    lv_obj_t* eye_r = lv_obj_create(g_fallback_face);
    lv_obj_set_size(eye_r, 20, 26);
    lv_obj_set_pos(eye_r, 94, 42);
    lv_obj_set_style_radius(eye_r, LV_RADIUS_CIRCLE, 0);
    lv_obj_set_style_bg_color(eye_r, lv_color_hex(0x38BDF8), 0);
    lv_obj_set_style_border_width(eye_r, 0, 0);

    g_fallback_mouth = lv_obj_create(g_fallback_face);
    lv_obj_set_size(g_fallback_mouth, 42, 8);
    lv_obj_set_pos(g_fallback_mouth, 54, 96);
    lv_obj_set_style_radius(g_fallback_mouth, 8, 0);
    lv_obj_set_style_bg_color(g_fallback_mouth, lv_color_hex(0xF8FAFC), 0);
    lv_obj_set_style_border_width(g_fallback_mouth, 0, 0);

    // Full-screen 320x240 character image (hidden until slot 0 arrives)
    g_avatar_img = lv_image_create(g_avatar_frame);
    lv_obj_set_pos(g_avatar_img, 0, 0);
    lv_obj_add_flag(g_avatar_img, LV_OBJ_FLAG_HIDDEN);

    // Minimal floating top-left translucent status pill
    g_badge_box = lv_obj_create(scr);
    lv_obj_set_pos(g_badge_box, 8, 8);
    lv_obj_set_size(g_badge_box, 104, 24);
    lv_obj_set_style_radius(g_badge_box, 12, 0);
    lv_obj_set_style_bg_color(g_badge_box, lv_color_hex(0x0F172A), 0);
    lv_obj_set_style_bg_opa(g_badge_box, LV_OPA_70, 0);
    lv_obj_set_style_border_color(g_badge_box, lv_color_hex(0x334155), 0);
    lv_obj_set_style_border_width(g_badge_box, 1, 0);
    lv_obj_set_style_pad_all(g_badge_box, 0, 0);
    lv_obj_clear_flag(g_badge_box, LV_OBJ_FLAG_SCROLLABLE);

    g_conn_dot = lv_obj_create(g_badge_box);
    lv_obj_set_size(g_conn_dot, 8, 8);
    lv_obj_set_pos(g_conn_dot, 8, 7);
    lv_obj_set_style_radius(g_conn_dot, LV_RADIUS_CIRCLE, 0);
    lv_obj_set_style_border_width(g_conn_dot, 0, 0);
    lv_obj_set_style_bg_color(g_conn_dot, lv_color_hex(0x475569), 0);

    g_badge_lbl = lv_label_create(g_badge_box);
    lv_label_set_text(g_badge_lbl, "PTT IDLE");
    lv_obj_set_pos(g_badge_lbl, 22, 4);
    lv_obj_set_style_text_color(g_badge_lbl, lv_color_hex(0xE2E8F0), 0);
    lv_obj_set_style_text_font(g_badge_lbl, &lv_font_montserrat_12, 0);

    // WeChat-style circular Hold-to-Talk (PTT) button centered at bottom
    g_btn_ptt = lv_button_create(scr);
    lv_obj_set_size(g_btn_ptt, 68, 68);
    lv_obj_set_pos(g_btn_ptt, 126, 160);
    lv_obj_set_style_radius(g_btn_ptt, LV_RADIUS_CIRCLE, 0);
    lv_obj_set_style_bg_color(g_btn_ptt, lv_color_hex(0x0F172A), 0);
    lv_obj_set_style_bg_opa(g_btn_ptt, LV_OPA_70, 0);
    lv_obj_set_style_border_color(g_btn_ptt, lv_color_hex(0x38BDF8), 0);
    lv_obj_set_style_border_width(g_btn_ptt, 3, 0);
    lv_obj_set_style_shadow_width(g_btn_ptt, 12, 0);
    lv_obj_set_style_shadow_color(g_btn_ptt, lv_color_hex(0x000000), 0);
    lv_obj_set_style_shadow_opa(g_btn_ptt, LV_OPA_50, 0);
    lv_obj_set_style_pad_all(g_btn_ptt, 0, 0);
    lv_obj_clear_flag(g_btn_ptt, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_set_ext_click_area(g_btn_ptt, 10);
    lv_obj_add_event_cb(g_btn_ptt, ptt_btn_cb, LV_EVENT_PRESSED, nullptr);
    lv_obj_add_event_cb(g_btn_ptt, ptt_btn_cb, LV_EVENT_RELEASED, nullptr);
    lv_obj_add_event_cb(g_btn_ptt, ptt_btn_cb, LV_EVENT_PRESS_LOST, nullptr);

    g_btn_ptt_lbl = lv_label_create(g_btn_ptt);
    lv_label_set_text(g_btn_ptt_lbl, LV_SYMBOL_AUDIO "\nHOLD");
    lv_obj_set_style_text_align(g_btn_ptt_lbl, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_set_style_text_color(g_btn_ptt_lbl, lv_color_hex(0xE2E8F0), 0);
    lv_obj_set_style_text_font(g_btn_ptt_lbl, &lv_font_montserrat_12, 0);
    lv_obj_center(g_btn_ptt_lbl);

    // Subtle hidden meta labels kept for compatibility
    g_lbl_name = lv_label_create(scr);
    lv_obj_add_flag(g_lbl_name, LV_OBJ_FLAG_HIDDEN);
    g_lbl_form = lv_label_create(scr);
    lv_obj_add_flag(g_lbl_form, LV_OBJ_FLAG_HIDDEN);

    // Ultra-thin 6px full-width bottom voice level bar
    g_level_bar = lv_bar_create(scr);
    lv_obj_set_pos(g_level_bar, 0, 234);
    lv_obj_set_size(g_level_bar, 320, 6);
    lv_bar_set_range(g_level_bar, 0, 100);
    lv_bar_set_value(g_level_bar, 0, LV_ANIM_OFF);
    lv_obj_set_style_bg_color(g_level_bar, lv_color_hex(0x0F172A), LV_PART_MAIN);
    lv_obj_set_style_bg_opa(g_level_bar, LV_OPA_60, LV_PART_MAIN);
    lv_obj_set_style_bg_color(g_level_bar, lv_color_hex(0x22C55E), LV_PART_INDICATOR);
    lv_obj_set_style_radius(g_level_bar, 0, LV_PART_MAIN);
    lv_obj_set_style_radius(g_level_bar, 0, LV_PART_INDICATOR);
}

void parse_simple_json_str(const char* json, const char* key, char* out, size_t out_sz) {
    char pat[32];
    std::snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    const char* p = std::strstr(json, pat);
    if (!p) return;
    p += std::strlen(pat);
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < out_sz) {
        out[i++] = *p++;
    }
    out[i] = '\0';
}

void handle_rx_packet(uint8_t type, const uint8_t* payload, uint16_t len) {
    g_host_connected.store(true);
    if (type == kPktPing) {
        send_hello();
    } else if (type == kPktSetMeta) {
        char buf[160];
        size_t cp = std::min<size_t>(len, sizeof(buf) - 1);
        std::memcpy(buf, payload, cp);
        buf[cp] = '\0';
        if (xSemaphoreTake(g_meta_mutex, pdMS_TO_TICKS(20)) == pdTRUE) {
            parse_simple_json_str(buf, "name", g_meta_name, sizeof(g_meta_name));
            parse_simple_json_str(buf, "form", g_meta_form, sizeof(g_meta_form));
            g_meta_dirty.store(true);
            xSemaphoreGive(g_meta_mutex);
        }
    } else if (type == kPktImgBegin && len >= 5) {
        uint8_t slot = payload[0];
        if (slot < 2 && g_avatar_buf[slot] != nullptr) {
            g_avatar_ready[slot].store(false);
        }
    } else if (type == kPktImgChunk && len > 5) {
        uint8_t slot = payload[0];
        uint32_t offset = static_cast<uint32_t>(payload[1]) |
                          (static_cast<uint32_t>(payload[2]) << 8) |
                          (static_cast<uint32_t>(payload[3]) << 16) |
                          (static_cast<uint32_t>(payload[4]) << 24);
        size_t data_len = len - 5;
        if (slot < 2 && g_avatar_buf[slot] != nullptr && offset + data_len <= kAvatarBytes) {
            std::memcpy(g_avatar_buf[slot] + offset, payload + 5, data_len);
        }
    } else if (type == kPktImgEnd && len >= 1) {
        uint8_t slot = payload[0];
        if (slot < 2 && g_avatar_buf[slot] != nullptr) {
            g_avatar_ready[slot].store(true);
            g_avatar_dirty.store(true);
        }
    } else if (type == kPktSetState && len >= 2) {
        g_host_state.store(payload[0]);
        g_host_mouth_level.store(payload[1]);
    } else if (type == kPktSetVad && len >= 1) {
        g_vad_mode.store(payload[0] <= 2 ? payload[0] : 0);
    } else if (type == kPktSetPtt && len >= 1) {
        g_host_ptt_held.store(payload[0] != 0);
    }
}

void usb_rx_task(void*) {
    constexpr size_t kRxBufSize = 4096;
    auto* pkt_buf = static_cast<uint8_t*>(heap_caps_malloc(kRxBufSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    uint8_t tmp[256];

    enum class ParseState { kSync0, kSync1, kType, kLenLo, kLenHi, kPayload };
    ParseState st = ParseState::kSync0;
    uint8_t ptype = 0;
    uint16_t plen = 0;
    uint16_t ppos = 0;

    while (true) {
        int n = usb_serial_jtag_read_bytes(tmp, sizeof(tmp), pdMS_TO_TICKS(20));
        if (n <= 0) continue;
        for (int i = 0; i < n; ++i) {
            uint8_t b = tmp[i];
            switch (st) {
                case ParseState::kSync0:
                    if (b == kMagic0) st = ParseState::kSync1;
                    break;
                case ParseState::kSync1:
                    if (b == kMagic1) st = ParseState::kType;
                    else if (b != kMagic0) st = ParseState::kSync0;
                    break;
                case ParseState::kType:
                    ptype = b;
                    st = ParseState::kLenLo;
                    break;
                case ParseState::kLenLo:
                    plen = b;
                    st = ParseState::kLenHi;
                    break;
                case ParseState::kLenHi:
                    plen |= static_cast<uint16_t>(b) << 8;
                    if (plen > kRxBufSize) {
                        st = ParseState::kSync0;
                    } else if (plen == 0) {
                        handle_rx_packet(ptype, nullptr, 0);
                        st = ParseState::kSync0;
                    } else {
                        ppos = 0;
                        st = ParseState::kPayload;
                    }
                    break;
                case ParseState::kPayload:
                    pkt_buf[ppos++] = b;
                    if (ppos >= plen) {
                        handle_rx_packet(ptype, pkt_buf, plen);
                        st = ParseState::kSync0;
                    }
                    break;
            }
        }
    }
}

void audio_task(void*) {
    i2s_std_config_t audio_config = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(kSampleRate),
        .slot_cfg = I2S_STD_PHILIP_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = BSP_I2S_MCLK,
            .bclk = BSP_I2S_SCLK,
            .ws = BSP_I2S_LCLK,
            .dout = BSP_I2S_DOUT,
            .din = BSP_I2S_DSIN,
            .invert_flags = {},
        },
    };
    ESP_ERROR_CHECK(bsp_audio_init(&audio_config));
    esp_codec_dev_handle_t mic = bsp_audio_codec_microphone_init();
    if (mic == nullptr) {
        vTaskDelete(nullptr);
    }
    esp_codec_dev_sample_info_t fmt = {};
    fmt.sample_rate = kSampleRate;
    fmt.channel = 2;
    fmt.bits_per_sample = 16;
    ESP_ERROR_CHECK(esp_codec_dev_set_in_gain(mic, 36.0f));
    ESP_ERROR_CHECK(esp_codec_dev_open(mic, &fmt));

    // Stereo read buffer for 20ms (320 stereo frames = 640 int16 = 1280 bytes)
    auto* stereo_buf = static_cast<int16_t*>(
        heap_caps_malloc(kFrameSamples * 2 * sizeof(int16_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    auto* mono_buf = static_cast<int16_t*>(
        heap_caps_malloc(kFrameSamples * sizeof(int16_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    auto* preroll = static_cast<int16_t*>(
        heap_caps_malloc(kPreRollFrames * kFrameSamples * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    size_t preroll_head = 0;
    size_t preroll_filled = 0;

    float noise_floor = 260.0f;
    bool in_speech = false;
    int speech_on_frames = 0;
    int silence_frames = 0;
    int speech_total_frames = 0;
    uint32_t frame_idx = 0;

    // 1st-order vocal bandpass filter states (~260 Hz HPF + ~3400 Hz LPF @ 16kHz)
    // Strips desk hum/fan rumble (<250Hz) and crisp high-frequency clicks/hiss (>3.5kHz)
    float hp_prev_x = 0.0f;
    float hp_prev_y = 0.0f;
    float lp_prev_y = 0.0f;
    constexpr float kHpAlpha = 0.966f;  // fc ~= 265 Hz @ 48kHz
    constexpr float kLpAlpha = 0.308f;  // fc ~= 3400 Hz @ 48kHz

    while (true) {
        int res = esp_codec_dev_read(mic, stereo_buf, kFrameSamples * 2 * sizeof(int16_t));
        if (res != ESP_CODEC_DEV_OK) {
            vTaskDelay(pdMS_TO_TICKS(5));
            continue;
        }

        // Extract left mic channel, apply vocal bandpass, compute band RMS, peak & ZCR
        double sq_sum = 0.0;
        float peak = 0.0f;
        int zcr_count = 0;
        float prev_bp = 0.0f;
        for (size_t i = 0; i < kFrameSamples; ++i) {
            int16_t s = stereo_buf[i * 2];
            mono_buf[i] = s;
            float x = static_cast<float>(s);
            float hp = kHpAlpha * (hp_prev_y + x - hp_prev_x);
            hp_prev_x = x;
            hp_prev_y = hp;
            float bp = lp_prev_y + kLpAlpha * (hp - lp_prev_y);
            lp_prev_y = bp;

            sq_sum += static_cast<double>(bp) * static_cast<double>(bp);
            float ab = std::fabs(bp);
            if (ab > peak) peak = ab;
            if (i > 0 && ((bp >= 0.0f && prev_bp < 0.0f) || (bp < 0.0f && prev_bp >= 0.0f))) {
                ++zcr_count;
            }
            prev_bp = bp;
        }
        float rms = static_cast<float>(std::sqrt(sq_sum / static_cast<double>(kFrameSamples)));
        float zcr = static_cast<float>(zcr_count) / static_cast<float>(kFrameSamples);
        float crest = (rms > 1.0f) ? (peak / rms) : 0.0f;

        // Voice-likeness gate: reject sharp keyboard/click impulses (high crest) & pure hiss (high ZCR)
        bool voice_like_shape = (zcr >= 0.015f && zcr <= 0.36f) && (crest < 6.8f);

        uint8_t vad_mode = g_vad_mode.load();
        float min_on = (vad_mode == 0) ? 720.0f : (vad_mode == 1 ? 520.0f : 360.0f);
        float mul_on = (vad_mode == 0) ? 3.5f : (vad_mode == 1 ? 2.9f : 2.3f);
        float min_off = (vad_mode == 0) ? 420.0f : (vad_mode == 1 ? 300.0f : 220.0f);
        float mul_off = (vad_mode == 0) ? 2.1f : (vad_mode == 1 ? 1.8f : 1.5f);
        int req_frames = (vad_mode == 0) ? 5 : (vad_mode == 1 ? 4 : 3);  // 100ms / 80ms / 60ms

        uint8_t hstate = g_host_state.load();
        bool host_ptt = g_host_ptt_held.load();
        bool ptt_now = g_hw_ptt_held.load() || host_ptt;
        constexpr int kMaxHwPttFrames = 6000;  // 60 seconds max per physical button hold

        // Strict Hold-to-Talk: mic opens while button or host live mode is active (host live mode has no 60s cutoff)
        if (ptt_now) {
            if (!in_speech) {
                in_speech = true;
                speech_total_frames = 0;
                g_vad_active.store(true);
                uint8_t ptt_flag = 1;
                send_frame(kPktAudioStart, &ptt_flag, 1);
            }
            if (host_ptt || speech_total_frames < kMaxHwPttFrames) {
                send_frame(kPktAudioPcm, mono_buf, static_cast<uint16_t>(kFrameSamples * sizeof(int16_t)));
                if (!host_ptt) ++speech_total_frames;
            }
        } else {
            if (in_speech) {
                in_speech = false;
                g_vad_active.store(false);
                uint8_t ptt_flag = 1;
                send_frame(kPktAudioEnd, &ptt_flag, 1);
            }
            // Gently track ambient noise floor for level-meter normalization while idle
            noise_floor = noise_floor * 0.985f + rms * 0.015f;
            noise_floor = std::clamp(noise_floor, 80.0f, 1500.0f);
        }

        // Suppress unused variable warnings
        (void)voice_like_shape;
        (void)vad_mode;
        (void)min_on;
        (void)mul_on;
        (void)min_off;
        (void)mul_off;
        (void)req_frames;
        (void)speech_on_frames;
        (void)silence_frames;
        (void)preroll;
        (void)preroll_head;
        (void)preroll_filled;

        // Normalize level 0..100 for UI bar & lip-sync (0 when mic is closed!)
        float above_noise = std::max(0.0f, rms - noise_floor * 1.2f);
        uint16_t mic_lvl = in_speech ? static_cast<uint16_t>(std::clamp(above_noise / 24.0f, 0.0f, 100.0f)) : 0;
        uint16_t display_lvl = (hstate == kStateAvatarSpeaking) ? g_host_mouth_level.load() : mic_lvl;
        g_audio_level.store(display_lvl);
        g_noise_floor.store(static_cast<uint16_t>(noise_floor));

        // Natural lip-sync flapping: open when speaking & (loud or rhythmic open phase)
        bool speaking_now = in_speech || (hstate == kStateAvatarSpeaking && g_host_mouth_level.load() > 10);
        bool mouth = false;
        if (speaking_now) {
            bool beat = ((frame_idx / 8) % 2) == 0;  // ~80ms cadence @ 10ms frames
            mouth = (display_lvl > 22) ? (beat || display_lvl > 55) : beat;
        }
        g_mouth_open.store(mouth);

        // Send telemetry every 40ms (every 4th 10ms frame)
        if ((frame_idx % 4) == 0) {
            uint8_t tel[6];
            tel[0] = in_speech ? 1 : 0;
            tel[1] = mouth ? 1 : 0;
            tel[2] = static_cast<uint8_t>(display_lvl & 0xFF);
            tel[3] = static_cast<uint8_t>((display_lvl >> 8) & 0xFF);
            uint16_t nf = g_noise_floor.load();
            tel[4] = static_cast<uint8_t>(nf & 0xFF);
            tel[5] = static_cast<uint8_t>((nf >> 8) & 0xFF);
            send_frame(kPktTelemetry, tel, sizeof(tel));
        }

        ++frame_idx;
    }
}

void ui_task(void*) {
    bool last_mouth = false;
    bool last_has_avatar = false;
    uint8_t last_visual_state = 255;
    bool last_ptt_held = false;
    bool last_conn = false;

    while (true) {
        if (bsp_display_lock(40)) {
            // Connection indicator
            bool conn = g_host_connected.load();
            if (conn != last_conn) {
                last_conn = conn;
                lv_obj_set_style_bg_color(g_conn_dot, lv_color_hex(conn ? 0x22C55E : 0x475569), 0);
            }

            // Update meta text if changed
            if (g_meta_dirty.exchange(false)) {
                if (xSemaphoreTake(g_meta_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
                    lv_label_set_text(g_lbl_name, g_meta_name);
                    lv_label_set_text(g_lbl_form, g_meta_form);
                    xSemaphoreGive(g_meta_mutex);
                }
            }

            // Determine visual state (PTT holding takes immediate visual priority!)
            uint8_t hstate = g_host_state.load();
            bool ptt_held = g_hw_ptt_held.load() || g_host_ptt_held.load();
            bool vad = g_vad_active.load();
            uint8_t vstate = kStateIdle;
            if (ptt_held || vad) vstate = kStateUserSpeaking;
            else if (hstate == kStateAvatarSpeaking) vstate = kStateAvatarSpeaking;
            else if (hstate == kStateThinking) vstate = kStateThinking;

            if (vstate != last_visual_state) {
                last_visual_state = vstate;
                if (vstate == kStateUserSpeaking) {
                    lv_label_set_text(g_badge_lbl, "HOLD REC");
                    lv_obj_set_style_bg_color(g_badge_box, lv_color_hex(0x7F1D1D), 0);
                    lv_obj_set_style_border_color(g_badge_box, lv_color_hex(0xEF4444), 0);
                    lv_obj_set_style_border_color(g_avatar_frame, lv_color_hex(0xEF4444), 0);
                    lv_obj_set_style_bg_color(g_level_bar, lv_color_hex(0xEF4444), LV_PART_INDICATOR);
                } else if (vstate == kStateThinking) {
                    lv_label_set_text(g_badge_lbl, "THINKING");
                    lv_obj_set_style_bg_color(g_badge_box, lv_color_hex(0x451A03), 0);
                    lv_obj_set_style_border_color(g_badge_box, lv_color_hex(0xF59E0B), 0);
                    lv_obj_set_style_border_color(g_avatar_frame, lv_color_hex(0xF59E0B), 0);
                    lv_obj_set_style_bg_color(g_level_bar, lv_color_hex(0xF59E0B), LV_PART_INDICATOR);
                } else if (vstate == kStateAvatarSpeaking) {
                    lv_label_set_text(g_badge_lbl, "RP VOICE");
                    lv_obj_set_style_bg_color(g_badge_box, lv_color_hex(0x3B0764), 0);
                    lv_obj_set_style_border_color(g_badge_box, lv_color_hex(0xA855F7), 0);
                    lv_obj_set_style_border_color(g_avatar_frame, lv_color_hex(0xA855F7), 0);
                    lv_obj_set_style_bg_color(g_level_bar, lv_color_hex(0xA855F7), LV_PART_INDICATOR);
                } else {
                    lv_label_set_text(g_badge_lbl, "PTT IDLE");
                    lv_obj_set_style_bg_color(g_badge_box, lv_color_hex(0x1E293B), 0);
                    lv_obj_set_style_border_color(g_badge_box, lv_color_hex(0x334155), 0);
                    lv_obj_set_style_border_color(g_avatar_frame, lv_color_hex(0x263245), 0);
                    lv_obj_set_style_bg_color(g_level_bar, lv_color_hex(0x38BDF8), LV_PART_INDICATOR);
                }
            }

            if (ptt_held != last_ptt_held) {
                last_ptt_held = ptt_held;
                if (ptt_held) {
                    lv_obj_set_style_bg_color(g_btn_ptt, lv_color_hex(0xDC2626), 0);
                    lv_obj_set_style_bg_opa(g_btn_ptt, LV_OPA_90, 0);
                    lv_obj_set_style_border_color(g_btn_ptt, lv_color_hex(0xFCA5A5), 0);
                    lv_obj_set_style_border_width(g_btn_ptt, 4, 0);
                    lv_label_set_text(g_btn_ptt_lbl, LV_SYMBOL_AUDIO "\nREC");
                    lv_obj_set_style_text_color(g_btn_ptt_lbl, lv_color_hex(0xFFFFFF), 0);
                } else {
                    lv_obj_set_style_bg_color(g_btn_ptt, lv_color_hex(0x0F172A), 0);
                    lv_obj_set_style_bg_opa(g_btn_ptt, LV_OPA_70, 0);
                    lv_obj_set_style_border_color(g_btn_ptt, lv_color_hex(0x38BDF8), 0);
                    lv_obj_set_style_border_width(g_btn_ptt, 3, 0);
                    lv_label_set_text(g_btn_ptt_lbl, LV_SYMBOL_AUDIO "\nHOLD");
                    lv_obj_set_style_text_color(g_btn_ptt_lbl, lv_color_hex(0xE2E8F0), 0);
                }
            }

            // Update level bar
            lv_bar_set_value(g_level_bar, static_cast<int32_t>(g_audio_level.load()), LV_ANIM_OFF);

            // Swap idle/talking avatar image
            bool has_idle = g_avatar_ready[0].load();
            bool has_talk = g_avatar_ready[1].load();
            bool mouth = g_mouth_open.load();
            bool dirty = g_avatar_dirty.exchange(false);

            if (has_idle) {
                if (!last_has_avatar) {
                    last_has_avatar = true;
                    lv_obj_add_flag(g_fallback_face, LV_OBJ_FLAG_HIDDEN);
                    lv_obj_clear_flag(g_avatar_img, LV_OBJ_FLAG_HIDDEN);
                    dirty = true;
                }
                if (dirty || mouth != last_mouth) {
                    last_mouth = mouth;
                    int slot = (mouth && has_talk) ? 1 : 0;
                    lv_image_set_src(g_avatar_img, &g_avatar_dsc[slot]);
                    lv_obj_invalidate(g_avatar_img);
                }
            } else if (mouth != last_mouth) {
                last_mouth = mouth;
                // Animate fallback cartoon face mouth
                if (mouth) {
                    lv_obj_set_size(g_fallback_mouth, 46, 30);
                    lv_obj_set_pos(g_fallback_mouth, 40, 72);
                    lv_obj_set_style_radius(g_fallback_mouth, 14, 0);
                    lv_obj_set_style_bg_color(g_fallback_mouth, lv_color_hex(0xF43F5E), 0);
                } else {
                    lv_obj_set_size(g_fallback_mouth, 38, 8);
                    lv_obj_set_pos(g_fallback_mouth, 44, 78);
                    lv_obj_set_style_radius(g_fallback_mouth, 8, 0);
                    lv_obj_set_style_bg_color(g_fallback_mouth, lv_color_hex(0xF8FAFC), 0);
                }
            }

            bsp_display_unlock();
        }
        vTaskDelay(pdMS_TO_TICKS(33));  // ~30 FPS UI refresh
    }
}

}  // namespace

extern "C" void app_main(void) {
    g_tx_mutex = xSemaphoreCreateMutex();
    g_meta_mutex = xSemaphoreCreateMutex();

    // Allocate 2x 180x180 RGB565 avatar buffers in PSRAM
    for (int s = 0; s < 2; ++s) {
        g_avatar_buf[s] = static_cast<uint8_t*>(
            heap_caps_calloc(1, kAvatarBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        g_avatar_dsc[s].header.magic = LV_IMAGE_HEADER_MAGIC;
        g_avatar_dsc[s].header.cf = LV_COLOR_FORMAT_RGB565;
        g_avatar_dsc[s].header.flags = 0;
        g_avatar_dsc[s].header.w = kAvatarW;
        g_avatar_dsc[s].header.h = kAvatarH;
        g_avatar_dsc[s].header.stride = kAvatarW * 2;
        g_avatar_dsc[s].data_size = kAvatarBytes;
        g_avatar_dsc[s].data = g_avatar_buf[s];
    }

    // Install USB Serial/JTAG driver for 48kHz binary framing (96 KB/s)
    usb_serial_jtag_driver_config_t usb_cfg = {
        .tx_buffer_size = 16384,
        .rx_buffer_size = 8192,
    };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb_cfg));

    // Start CoreS3 display & touch
    bsp_display_start();
    bsp_display_lock(0);
    init_ui();
    bsp_display_unlock();
    bsp_display_backlight_on();

    send_hello();

    // Launch worker tasks
    xTaskCreatePinnedToCore(usb_rx_task, "usb_rx", 6144, nullptr, 5, nullptr, 0);
    xTaskCreatePinnedToCore(audio_task, "audio_vad", 8192, nullptr, 6, nullptr, 1);
    xTaskCreatePinnedToCore(ui_task, "ui_loop", 6144, nullptr, 4, nullptr, 0);
}
