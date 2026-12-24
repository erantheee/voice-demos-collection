idf_component_register(
    SRCS "app_main.cpp"
    INCLUDE_DIRS "."
    REQUIRES driver esp_timer freertos esp_codec_dev espressif__m5stack_core_s3 lvgl__lvgl
)
