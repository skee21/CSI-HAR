#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "nvs_flash.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_log.h"

#define TAG "ESP_NOW_RX"

typedef struct {
    int rssi;
    int data_len;
    int8_t buf[256];
} csi_packet_t;

QueueHandle_t csi_queue;

static void csi_cb(void *ctx, wifi_csi_info_t *info) {
    if (!info || !info->buf || info->len > 256) return;
    
    csi_packet_t pkt;
    pkt.rssi = info->rx_ctrl.rssi;
    pkt.data_len = info->len;
    memcpy(pkt.buf, info->buf, info->len);
    
    xQueueSendFromISR(csi_queue, &pkt, NULL);
}

void uart_task(void *pvParameter) {
    csi_packet_t pkt;
    char out_buf[1024];
    while(1) {
        if(xQueueReceive(csi_queue, &pkt, portMAX_DELAY)) {
            int offset = snprintf(out_buf, sizeof(out_buf), "CSI_DATA,espnow,FF:FF:FF:FF:FF:FF,%d,0,0,0,0,0,0,0,0,[", pkt.rssi);
            for (int i = 0; i < pkt.data_len && offset < sizeof(out_buf) - 8; i++) {
                offset += snprintf(out_buf + offset, sizeof(out_buf) - offset, "%d ", pkt.buf[i]);
            }
            snprintf(out_buf + offset, sizeof(out_buf) - offset, "]\n");
            printf("%s", out_buf);
        }
    }
}

void app_main(void) {
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    csi_queue = xQueueCreate(64, sizeof(csi_packet_t));
    xTaskCreatePinnedToCore(uart_task, "uart_task", 4096, NULL, 5, NULL, 1);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(ESP_IF_WIFI_STA, WIFI_BW_HT20));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(6, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

    ESP_ERROR_CHECK(esp_now_init());

    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = true,
        .ltf_merge_en      = true,
        .channel_filter_en = false,
        .manu_scale        = false,
        .shift             = false,
    };
    
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(csi_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    ESP_LOGI(TAG, "ESP-NOW RX Initialized. Listening for CSI data on Channel 6...");
}
