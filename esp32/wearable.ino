#include <BluetoothSerial.h>
#include <esp_timer.h>
#include <freertos/queue.h>

#define DEV_NAME "climbtrics-wearable-2"

#define FAIL_GPIO_PIN 2
#define SEMG_GPIO_PIN 36

#define SAMPLE_SEMG_F 50
#define SAMPLE_SEMG_READ_PLACEHOLDER true

#define SEMG_SAMPLE_BATCH_SAMPLE_SIZE 5

struct SemgSampleBatch {
  int64_t ts;
  uint32_t i;

  uint16_t samples[SEMG_SAMPLE_BATCH_SAMPLE_SIZE];
};

BluetoothSerial btSerial = {};

QueueHandle_t semgSampleBatchQueueHandle = nullptr;
TaskHandle_t writeSemgSampleBatchQueueHandle = nullptr;

TaskHandle_t sampleSemgHandle = nullptr;
constexpr uint64_t sampleSemgT = 1'000'000 / SAMPLE_SEMG_F;
esp_timer_handle_t sampleSemgTimerHandle = nullptr;

// Undefined if sampleSemgHandle is nullptr
void deleteSampleSemg() {
  vTaskDelete(sampleSemgHandle);
  sampleSemgHandle = nullptr;
}
// Undefined if isActive is false and esp_timer_is_active(sampleSemgTimerHandle) is true
void deleteSampleSemgTimer(bool isActive) {
  if (isActive) {
    esp_timer_stop(sampleSemgTimerHandle);
  }
  esp_timer_delete(sampleSemgTimerHandle);
  sampleSemgTimerHandle = nullptr;
}
// Undefined if semgSampleBatchQueueHandle is nullptr
void deleteSemgSampleBatchQueue() {
  vQueueDelete(semgSampleBatchQueueHandle);
  semgSampleBatchQueueHandle = nullptr;
}
// Undefined if writeSemgSampleBatchQueueHandle is nullptr
void deleteWriteSemgSampleBatchQueue() {
  vTaskDelete(writeSemgSampleBatchQueueHandle);
  writeSemgSampleBatchQueueHandle = nullptr;
}
void endBtSerial() {
  btSerial.end();
}

void error() {
  digitalWrite(FAIL_GPIO_PIN, HIGH);
}

void littleEndianAppend(uint8_t* packet, size_t* packetI, uint64_t v, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    packet[(*packetI)++] = static_cast<uint8_t>(v);
    v >>= 8;
  }
}

void sampleSemgCode(void*) {
  SemgSampleBatch batch = {};
  uint32_t nextBatchI = 0;

  size_t sampleI = 0;

  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

    if (!sampleI) {
      batch.i = nextBatchI++;
      batch.ts = esp_timer_get_time();
    }
    #if SAMPLE_SEMG_READ_PLACEHOLDER
      batch.samples[sampleI++] = 0;
    #else
      batch.samples[sampleI++] = analogRead(SEMG_GPIO_PIN);
    #endif

    if (sampleI == SEMG_SAMPLE_BATCH_SAMPLE_SIZE) {
      sampleI = 0;
      xQueueSend(semgSampleBatchQueueHandle, &batch, 0);
    }
  }
}
void writeSemgSampleBatchQueueCode(void*) {
  SemgSampleBatch batch = {};

  constexpr size_t size = sizeof(SemgSampleBatch::ts) + sizeof(SemgSampleBatch::i) + sizeof(SemgSampleBatch::samples);
  uint8_t packet[size] = {};

  for (;;) {
    if (xQueueReceive(semgSampleBatchQueueHandle, &batch, portMAX_DELAY) && btSerial.hasClient()) {
      size_t i = 0;
      littleEndianAppend(packet, &i, static_cast<uint64_t>(batch.ts), sizeof(SemgSampleBatch::ts));
      littleEndianAppend(packet, &i, static_cast<uint64_t>(batch.i), sizeof(SemgSampleBatch::i));
      for (auto v : batch.samples) {
        littleEndianAppend(packet, &i, static_cast<uint64_t>(v), sizeof(SemgSampleBatch::samples[0]));
      }

      btSerial.write(packet, size);
    }
  }
}

void setup() {
  analogReadResolution(12);
  analogSetPinAttenuation(SEMG_GPIO_PIN, ADC_11db);

  pinMode(FAIL_GPIO_PIN, OUTPUT);

  if (!btSerial.begin(DEV_NAME)) {
    error();
    return;
  }

  semgSampleBatchQueueHandle = xQueueCreate(64, sizeof(SemgSampleBatch));
  if (!semgSampleBatchQueueHandle) {
    endBtSerial();

    error();
    return;
  }

  if (xTaskCreate(writeSemgSampleBatchQueueCode, "writeSemgSampleBatchQueue", 2048, nullptr, 1, &writeSemgSampleBatchQueueHandle) != pdPASS) {
    deleteSemgSampleBatchQueue();
    endBtSerial();

    error();
    return;
  }

  if (xTaskCreate(sampleSemgCode, "sampleSemg", 2048, nullptr, 2, &sampleSemgHandle) != pdPASS) {
    deleteWriteSemgSampleBatchQueue();
    deleteSemgSampleBatchQueue();
    endBtSerial();
    
    error();
    return;
  }

  esp_timer_create_args_t sampleSemgTimerArgs = {
    .callback = [](void*) {
      xTaskNotifyGive(sampleSemgHandle);
    },
    .dispatch_method = ESP_TIMER_TASK,
    .name = "sampleSemgTimer",
  };

  if (esp_timer_create(&sampleSemgTimerArgs, &sampleSemgTimerHandle) != ESP_OK) {
    deleteSampleSemg();
    deleteWriteSemgSampleBatchQueue();
    deleteSemgSampleBatchQueue();
    endBtSerial();

    error();
    return;
  }

  if (esp_timer_start_periodic(sampleSemgTimerHandle, sampleSemgT) != ESP_OK) {
    deleteSampleSemg();
    deleteSampleSemgTimer(false);
    deleteWriteSemgSampleBatchQueue();
    deleteSemgSampleBatchQueue();
    endBtSerial();

    error();
    return;
  }
}
void loop() {
  delay(1'000);
}
