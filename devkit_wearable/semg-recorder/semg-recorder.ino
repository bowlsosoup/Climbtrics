#include <Arduino.h>
#include <esp_timer.h>

// XIAO ESP32-C3 GPIO3. CSV: sample_index,timestamp_us,adc_raw.
constexpr int SEMG_GPIO_PIN = 3;
constexpr uint32_t SAMPLE_PERIOD_US = 20000; // 50 Hz.
uint32_t nextSampleUs;
uint32_t sampleIndex = 0;

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(SEMG_GPIO_PIN, ADC_11db);
  nextSampleUs = micros();
}

void loop() {
  const uint32_t now = micros();
  if (static_cast<int32_t>(now - nextSampleUs) < 0) {
    delay(1);
    return;
  }
  // Record gaps instead of taking back-to-back readings after missed intervals.
  const uint32_t missed = (now - nextSampleUs) / SAMPLE_PERIOD_US;
  sampleIndex += missed;
  nextSampleUs += (missed + 1) * SAMPLE_PERIOD_US;
  const int64_t timestamp = esp_timer_get_time();
  const uint16_t value = analogRead(SEMG_GPIO_PIN);
  char row[64];
  const int length = snprintf(row, sizeof(row), "%lu,%lld,%u\n",
                              static_cast<unsigned long>(sampleIndex++),
                              static_cast<long long>(timestamp),
                              static_cast<unsigned>(value));
  // Avoid blocking acquisition if the computer isn't reading serial output.
  if (length > 0 && length < static_cast<int>(sizeof(row)) &&
      Serial && Serial.availableForWrite() >= length) {
    Serial.write(reinterpret_cast<const uint8_t*>(row), length);
  }
}
