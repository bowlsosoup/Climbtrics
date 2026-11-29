#include <Arduino.h>

// Provisional Thomas/shared envelope thresholds from thomas.csv and keen.csv.
// These depend on electrode placement, analog gain, and ADC attenuation.
constexpr int SEMG_GPIO_PIN = 3;
constexpr uint32_t EMG_PERIOD_US = 20000; // Match the recording's 50 Hz.
constexpr float FLEX_ON_COUNTS = 855.0f;
constexpr float FLEX_OFF_COUNTS = 845.0f;
constexpr uint32_t EMG_CONFIRM_US = 150000;
uint32_t lastEmgUs;
bool flexing = false;
bool debugEmg = false;

void updateEmg(uint32_t now) {
  if (now - lastEmgUs < EMG_PERIOD_US) return;
  lastEmgUs = now;
  static uint16_t window[5] = {};
  static uint8_t position = 0, count = 0;
  static uint32_t sum = 0;
  static bool pending = false;
  static uint32_t pendingSince = 0;
  const uint16_t raw = analogRead(SEMG_GPIO_PIN);
  sum -= window[position];
  window[position] = raw;
  sum += raw;
  position = (position + 1) % 5;
  if (count < 5) ++count;
  if (count < 5) return;
  const float average = sum / 5.0f;
  static uint32_t lastDebugUs = 0;
  if (debugEmg && now - lastDebugUs >= 200000) {
    lastDebugUs = now;
    Serial.printf("raw=%u average=%.1f state=%s on=%.0f off=%.0f\n",
                  static_cast<unsigned>(raw), average,
                  flexing ? "Flexing" : "Relaxing",
                  FLEX_ON_COUNTS, FLEX_OFF_COUNTS);
  }
  const bool transition = flexing ? average <= FLEX_OFF_COUNTS
                                  : average >= FLEX_ON_COUNTS;
  if (!transition) {
    pending = false;
    return;
  }
  if (!pending) {
    pending = true;
    pendingSince = now;
  }
  if (now - pendingSince >= EMG_CONFIRM_US) {
    flexing = !flexing;
    pending = false;
    Serial.println(flexing ? "Flexing" : "Relaxing");
  }
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(SEMG_GPIO_PIN, ADC_11db);
  Serial.println("Ready: GPIO3, flex >=855, relax <=845, confirm 150ms. Send d to toggle diagnostics.");
  lastEmgUs = micros();
}

void loop() {
  while (Serial.available()) {
    if (Serial.read() == 'd') {
      debugEmg = !debugEmg;
      Serial.println(debugEmg ? "Diagnostics on" : "Diagnostics off");
    }
  }
  updateEmg(micros());
  delay(1);
}
