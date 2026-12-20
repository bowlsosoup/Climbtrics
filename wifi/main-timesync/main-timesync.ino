#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <atomic>
#include <Wire.h>

#include <Adafruit_AHRS.h>
#include <esp_random.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <math.h>
#include <string.h>

// Set uniquely to 1 through 5 before each upload.
constexpr uint8_t DEVICE_ID = 4;
static_assert(DEVICE_ID >= 1 && DEVICE_ID <= 5, "Invalid wearable ID");
constexpr char WIFI_SSID[] = "Climbtrics";
constexpr int WIFI_CHANNEL = 6;
const IPAddress PI_ADDRESS(10, 42, 0, 1);
constexpr uint16_t PI_PORT = 50000;
constexpr uint16_t WEARABLE_PORT = 50001;
#define SEMG_GPIO_PIN 4

#define SAMPLE_SEMG_F 50
#define SAMPLE_SEMG_READ_PLACEHOLDER false
#define SEMG_SAMPLE_BATCH_SAMPLE_SIZE 5


constexpr int I2C_SDA_PIN = 6; // XIAO ESP32-C3 D4
constexpr int I2C_SCL_PIN = 7; // XIAO ESP32-C3 D5

constexpr int BOOT_LED = 5;
constexpr int DEBUG_LED = 21;
// constexpr int IMU_CS_PIN = 8; // The working sketch held CS high for I2C mode

// The working sketch also drives GPIO9 low AFTER boot. GPIO9 is an ESP32-C3
// strapping pin: only enable this if the actual hardware requires it.
// A low GPIO9 when reset is sampled can select ROM download mode.
constexpr bool MATCH_WORKING_GPIO9 = true;
constexpr int WORKING_GPIO9_PIN = 9;

// MMC5983MA magnetometer register interface (7-bit I2C address 0b0110000 = 0x30).
constexpr uint8_t MAG_I2C_ADDR = 0x30;
constexpr uint8_t MAG_PRODUCT_ID_REG = 0x2F;
constexpr uint8_t MAG_EXPECTED_ID = 0x30;
constexpr uint8_t MAG_XOUT0 = 0x00;
constexpr uint8_t MAG_STATUS_REG = 0x08;
constexpr uint8_t MAG_MEAS_DONE = 1 << 0;
constexpr uint8_t MAG_AUTO_SET_RESET = 1 << 5;
constexpr uint8_t MAG_BW_200_HZ = 0b01;
constexpr uint8_t MAG_CONTINUOUS_200_HZ = (1 << 3) | 0b110;
constexpr float MAG_UT_PER_COUNT = 100.0f / 16384.0f;
constexpr int32_t MAG_ZERO_COUNT = 131072;
constexpr uint8_t MAG_CTRL0 = 0x09;
constexpr uint8_t MAG_CTRL1 = 0x0A;
constexpr uint8_t MAG_CTRL2 = 0x0B;

// LSM6-family register interface matching the known-working test sketch.
constexpr uint8_t IMU_WHO_AM_I = 0x0F;
constexpr uint8_t IMU_CTRL1_XL = 0x10;
constexpr uint8_t IMU_CTRL2_G = 0x11;
constexpr uint8_t IMU_CTRL3_C = 0x12;
constexpr uint8_t IMU_OUTX_L_G = 0x22;
// LSM6DSO32: CTRL1_XL=0x40 selects 104 Hz and +/-4 g.
// CTRL2_G=0x40 selects 104 Hz and +/-250 dps.
float accelGPerCount = 0.000122f; // Resolved during stationary startup calibration.
constexpr float GYRO_DPS_PER_COUNT = 0.00875f;

// Software fusion/sample frequency; batch transmissions occur at F / batch size.
#define SAMPLE_IMU_F 100
#ifndef SAMPLE_IMU_READ_PLACEHOLDER
#define SAMPLE_IMU_READ_PLACEHOLDER false
#endif
#define IMU_SAMPLE_BATCH_SAMPLE_SIZE 5

static_assert(SAMPLE_SEMG_F > 0 && SAMPLE_SEMG_F <= 1000, "Invalid sEMG frequency");
static_assert(SAMPLE_IMU_F > 0 && SAMPLE_IMU_F <= 1000, "Invalid IMU frequency");
static_assert(SEMG_SAMPLE_BATCH_SAMPLE_SIZE > 0 && SEMG_SAMPLE_BATCH_SAMPLE_SIZE <= 32,
              "Use 1 to 32 sEMG samples per batch");
static_assert(IMU_SAMPLE_BATCH_SAMPLE_SIZE > 0 && IMU_SAMPLE_BATCH_SAMPLE_SIZE <= 32,
              "Use 1 to 32 IMU samples per batch");
static_assert(sizeof(float) == 4, "Wire format requires 32-bit floats");

constexpr float GRAVITY_M_S2 = 9.80665f;
constexpr uint64_t sampleSemgT = 1'000'000 / SAMPLE_SEMG_F;
constexpr uint64_t sampleImuT = 1'000'000 / SAMPLE_IMU_F;

// Per-device calibration. Accel bias: m/s^2; gyro bias: deg/s.
// Raw acceleration transmitted below is untouched by these corrections.
constexpr float ACCEL_BIAS[3] = {};
constexpr float ACCEL_SCALE[3] = {1.0f, 1.0f, 1.0f};
// Calibrate these values in the assembled device. Apply the correction in the
// magnetometer frame, then map its axes and signs into the IMU frame.
constexpr float MAG_BIAS_UT[3] = {};
constexpr float MAG_CORRECTION[3][3] = {
  {1.0f, 0.0f, 0.0f},
  {0.0f, 1.0f, 0.0f},
  {0.0f, 0.0f, 1.0f},
};
constexpr uint8_t MAG_AXIS_FOR_IMU[3] = {0, 1, 2};
constexpr float MAG_SIGN_FOR_IMU[3] = {1.0f, 1.0f, 1.0f};
float gyroBias[3] = {}; // Estimated at boot while sensor is stationary (deg/s).

struct SemgSampleBatch {
  int64_t ts;
  uint32_t i;
  uint16_t samples[SEMG_SAMPLE_BATCH_SAMPLE_SIZE];
};

struct ImuSample {
  float quaternion[4];   // W, X, Y, Z, NXP 9-axis orientation
  float acceleration[3]; // Raw sensor X, Y, Z, m/s^2, INCLUDING gravity
};

struct ImuSampleBatch {
  int64_t ts;
  uint32_t i;
  ImuSample samples[IMU_SAMPLE_BATCH_SAMPLE_SIZE];
};

// UDP envelope: CTW1, type, device ID, boot ID (u32), receiver ID (u32).
// Integers are little-endian. A DATA datagram contains complete CLMB frames.
enum class UdpMessage : uint8_t { Hello = 1, Probe, Reply, Clock, Ack, Data };
constexpr size_t UDP_HEADER_SIZE = 14;
WiFiUDP udp;
uint32_t bootId = 0;
uint32_t receiverId = 0;
bool udpReady = false;

Adafruit_NXPSensorFusion filter;
bool readMag(float magUt[3]);
// Diagnostics: 2-second counters let us distinguish acquisition, fusion,
// queueing and UDP transmission failures without relying on a plot.
std::atomic<uint32_t> imuReadOk{0}, imuReadFail{0}, magReadFail{0};
std::atomic<uint32_t> imuQuatReject{0}, imuBatchQueued{0}, imuBatchSent{0};
std::atomic<uint32_t> imuTimerTicks{0};

QueueHandle_t semgSampleBatchQueueHandle = nullptr;
QueueHandle_t imuSampleBatchQueueHandle = nullptr;
TaskHandle_t sampleSemgHandle = nullptr;
TaskHandle_t sampleImuHandle = nullptr;
TaskHandle_t writeSampleBatchQueuesHandle = nullptr;
esp_timer_handle_t sampleSemgTimerHandle = nullptr;
esp_timer_handle_t sampleImuTimerHandle = nullptr;

// Both queues share one UDP task for telemetry and clock synchronization.
// Wire format (little-endian, no struct padding):
// "CLMB" | version:u8 (1=wearable uptime, 2=Pi monotonic) | type:u8 | payload_bytes:u16
// payload: first_sample_ts_us:i64 | batch_index:u32 | count:u16 | rate_hz:u16
//          followed by count samples (u16 sEMG, or 7 float32 values for IMU).
constexpr size_t PACKET_HEADER_SIZE = 8;
constexpr size_t BATCH_HEADER_SIZE = 16;
constexpr size_t SEMG_PACKET_SIZE = PACKET_HEADER_SIZE + BATCH_HEADER_SIZE +
                                   2 * SEMG_SAMPLE_BATCH_SAMPLE_SIZE;
constexpr size_t IMU_PACKET_SIZE = PACKET_HEADER_SIZE + BATCH_HEADER_SIZE +
                                  28 * IMU_SAMPLE_BATCH_SAMPLE_SIZE;

// Only the UDP task reads or updates the Pi clock.
struct PiClock {
  bool active;
  int64_t deviceAnchorUs;
  int64_t piAnchorUs;
  int32_t ratePpb;
  int64_t installedUs;
  int64_t transitionUs;

  int64_t toPiTime(int64_t localUs) const {
    const int64_t delta = localUs - deviceAnchorUs;
    const int64_t elapsed = localUs > installedUs ? localUs - installedUs : 0;
    // Slew offset changes by up to 2.5 ms per second so a periodic refresh
    // cannot send the clock backwards or jump at the next batch.
    const int64_t slew = elapsed / 400;
    int64_t remaining = 0;
    if (transitionUs > slew) remaining = transitionUs - slew;
    if (transitionUs < -slew) remaining = transitionUs + slew;
    return piAnchorUs + delta + delta * ratePpb / 1000000000LL + remaining;
  }
};
PiClock piClock = {};

void error() {
  Serial.println("[ERROR] operation failed");
}

void littleEndianAppend(uint8_t* packet, size_t* offset, uint64_t value, size_t bytes) {
  for (size_t i = 0; i < bytes; ++i) {
    packet[(*offset)++] = static_cast<uint8_t>(value);
    value >>= 8;
  }
}

bool sendUdp(UdpMessage kind, uint32_t receiver, const uint8_t* data, size_t length) {
  uint8_t header[UDP_HEADER_SIZE] = {'C', 'T', 'W', '1', static_cast<uint8_t>(kind), DEVICE_ID};
  size_t offset = 6;
  littleEndianAppend(header, &offset, bootId, 4);
  littleEndianAppend(header, &offset, receiver, 4);
  if (!udp.beginPacket(PI_ADDRESS, PI_PORT)) return false;
  udp.write(header, sizeof(header));
  if (length) udp.write(data, length);
  return udp.endPacket() == 1;
}

bool startWifi() {
  if (!WiFi.mode(WIFI_STA)) return false;
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);
  WiFi.setMinSecurity(WIFI_AUTH_OPEN);
  WiFi.begin(WIFI_SSID, nullptr, WIFI_CHANNEL);
  return true;
}

bool installPiClock(const uint8_t* payload, int64_t now) {
  PiClock next = {};
  memcpy(&next.deviceAnchorUs, payload, 8);
  memcpy(&next.piAnchorUs, payload + 8, 8);
  memcpy(&next.ratePpb, payload + 16, 4);
  if (next.deviceAnchorUs < 0 || next.deviceAnchorUs > now ||
      now - next.deviceAnchorUs > 5000000 || next.piAnchorUs < 0 ||
      next.piAnchorUs > INT64_MAX / 2 ||
      next.ratePpb < -300000 || next.ratePpb > 300000) return false;
  next.active = true;
  next.installedUs = now;
  if (piClock.active) {
    next.transitionUs = piClock.toPiTime(now) - next.toPiTime(now);
  }
  piClock = next;
  return true;
}

void receiveUdpControl() {
  // Bound work per pass so incoming control traffic cannot starve acquisition.
  for (int i = 0; i < 8; ++i) {
    const int length = udp.parsePacket();
    if (!length) return;
    const int64_t entered = esp_timer_get_time();
    uint8_t packet[UDP_HEADER_SIZE + 24];
    if (udp.remoteIP() != PI_ADDRESS || udp.remotePort() != PI_PORT ||
        length < UDP_HEADER_SIZE || length > sizeof(packet)) {
      udp.clear();
      continue;
    }
    if (udp.read(packet, length) != length || memcmp(packet, "CTW1", 4) ||
        packet[5] != DEVICE_ID) continue;
    uint32_t boot, receiver;
    memcpy(&boot, packet + 6, 4);
    memcpy(&receiver, packet + 10, 4);
    if (boot != bootId || !receiver) continue;
    uint8_t* payload = packet + UDP_HEADER_SIZE;
    const auto kind = static_cast<UdpMessage>(packet[4]);
    if (kind == UdpMessage::Probe && length == UDP_HEADER_SIZE + 4) {
      if (receiver != receiverId) {
        receiverId = receiver;
        piClock = {};
      }
      uint8_t reply[20];
      memcpy(reply, payload, 4);
      size_t offset = 4;
      littleEndianAppend(reply, &offset, entered, 8);
      littleEndianAppend(reply, &offset, esp_timer_get_time(), 8);
      sendUdp(UdpMessage::Reply, receiverId, reply, sizeof(reply));
    } else if (kind == UdpMessage::Clock && receiver == receiverId &&
               length == UDP_HEADER_SIZE + 24 && installPiClock(payload + 4, entered)) {
      sendUdp(UdpMessage::Ack, receiverId, payload, 4);
    }
  }
}

void floatAppend(uint8_t* packet, size_t* offset, float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  littleEndianAppend(packet, offset, bits, sizeof(bits));
}

void packetHeaderAppend(uint8_t* packet, size_t* offset, uint8_t type,
                        size_t packetSize, int64_t timestamp, uint32_t index,
                        uint16_t count, uint16_t rate) {
  memcpy(packet + *offset, "CLMB", 4);
  *offset += 4;
  packet[(*offset)++] = piClock.active ? 2 : 1;
  if (piClock.active) timestamp = piClock.toPiTime(timestamp);
  packet[(*offset)++] = type;
  littleEndianAppend(packet, offset, packetSize - PACKET_HEADER_SIZE, 2);
  littleEndianAppend(packet, offset, static_cast<uint64_t>(timestamp), 8);
  littleEndianAppend(packet, offset, index, 4);
  littleEndianAppend(packet, offset, count, 2);
  littleEndianAppend(packet, offset, rate, 2);
}

void sampleSemgCode(void*) {
  SemgSampleBatch batch = {};
  size_t sampleI = 0;
  uint32_t nextBatchI = 0;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    if (sampleI == 0) {
      batch.ts = esp_timer_get_time();
      batch.i = nextBatchI++;
    }
#if SAMPLE_SEMG_READ_PLACEHOLDER
    batch.samples[sampleI++] = 0;
#else
    batch.samples[sampleI++] = analogRead(SEMG_GPIO_PIN);
#endif
    //Serial.println(batch.samples[sampleI - 1]); // One value per line for Serial Plotter.
    if (sampleI == SEMG_SAMPLE_BATCH_SAMPLE_SIZE) {
      xQueueOverwrite(semgSampleBatchQueueHandle, &batch);
      xTaskNotifyGive(writeSampleBatchQueuesHandle);
      sampleI = 0;
    }
  }
}

void sampleImuCode(void*) {
  ImuSampleBatch batch = {};
  size_t sampleI = 0;
  uint32_t nextBatchI = 0;
  for (;;) {
    // Skip stale notifications instead of fabricating historical readings.
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    ImuSample sample = {};
#if SAMPLE_IMU_READ_PLACEHOLDER
    const int64_t timestamp = esp_timer_get_time();
    sample.quaternion[0] = 1.0f;
    sample.acceleration[2] = GRAVITY_M_S2;
#else
    float a[3], gyroDps[3];
    if (!readImu(a, gyroDps)) {
      ++imuReadFail;
      error();
      continue;
    }
    ++imuReadOk;
    const int64_t timestamp = esp_timer_get_time();
    float magUt[3];
    if (!readMag(magUt)) {
      ++magReadFail;
      continue;
    }

    // NXP uses a fixed timestep set by begin(). Inputs are deg/s, g and uT.
    filter.update(gyroDps[0] - gyroBias[0],
                  gyroDps[1] - gyroBias[1],
                  gyroDps[2] - gyroBias[2],
                  (a[0] - ACCEL_BIAS[0]) * ACCEL_SCALE[0] / GRAVITY_M_S2,
                  (a[1] - ACCEL_BIAS[1]) * ACCEL_SCALE[1] / GRAVITY_M_S2,
                  (a[2] - ACCEL_BIAS[2]) * ACCEL_SCALE[2] / GRAVITY_M_S2,
                  magUt[0], magUt[1], magUt[2]);

    filter.getQuaternion(&sample.quaternion[0], &sample.quaternion[1],
                         &sample.quaternion[2], &sample.quaternion[3]);
    bool valid = true;
    for (float value : sample.quaternion) {
      valid = valid && isfinite(value);
    }
    if (!valid) {
      ++imuQuatReject;
      error();
      filter.begin(SAMPLE_IMU_F);
      continue;
    }
    memcpy(sample.acceleration, a, sizeof(a));
#endif
    if (sampleI == 0) {
      batch.ts = timestamp;
      batch.i = nextBatchI++;
    }
    batch.samples[sampleI++] = sample;
    if (sampleI == IMU_SAMPLE_BATCH_SAMPLE_SIZE) {
      xQueueOverwrite(imuSampleBatchQueueHandle, &batch);
      ++imuBatchQueued;
      xTaskNotifyGive(writeSampleBatchQueuesHandle);
      sampleI = 0;
    }
  }
}

void writeSampleBatchQueuesCode(void*) {
  uint8_t packet[IMU_PACKET_SIZE + SEMG_PACKET_SIZE];
  SemgSampleBatch semgBatch;
  ImuSampleBatch imuBatch;
  unsigned long lastHello = 0;
  unsigned long lastWifiAttempt = millis();
  // Avoid IP fragmentation even if both batch sizes are increased.
  static_assert(sizeof(packet) + UDP_HEADER_SIZE <= 1200, "Telemetry datagram too large");
  for (;;) {
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(5) + 1);
    if (WiFi.status() == WL_CONNECTED && WiFi.channel() == WIFI_CHANNEL) {
      if (!udpReady) {
        udpReady = udp.begin(WEARABLE_PORT) == 1;
        if (udpReady) {
          // Rediscovery after Wi-Fi reconnect starts a fresh receiver session.
          do {
            bootId = esp_random();
          } while (!bootId);
          Serial.printf("[WiFi] Connected on channel %d, IP %s\n",
                        WiFi.channel(), WiFi.localIP().toString().c_str());
          lastHello = millis() - 1000;
        }
      }
      if (udpReady) {
        if (millis() - lastHello >= 1000) {
          sendUdp(UdpMessage::Hello, 0, nullptr, 0);
          lastHello = millis();
        }
        receiveUdpControl();
      }
    } else {
      if (udpReady) {
        udp.stop();
        udpReady = false;
        receiverId = 0;
        piClock = {};
      }
      if (millis() - lastWifiAttempt >= 5000) {
        WiFi.reconnect();
        lastWifiAttempt = millis();
      }
    }
    const bool hasImu = xQueueReceive(imuSampleBatchQueueHandle, &imuBatch, 0) == pdTRUE;
    const bool hasSemg = xQueueReceive(semgSampleBatchQueueHandle, &semgBatch, 0) == pdTRUE;
    if (!udpReady || !receiverId || (!hasImu && !hasSemg)) continue;

    size_t offset = 0;
    if (hasImu) {
      packetHeaderAppend(packet, &offset, 2, IMU_PACKET_SIZE, imuBatch.ts,
                         imuBatch.i, IMU_SAMPLE_BATCH_SAMPLE_SIZE, SAMPLE_IMU_F);
      for (const ImuSample& sample : imuBatch.samples) {
        for (float value : sample.quaternion) floatAppend(packet, &offset, value);
        for (float value : sample.acceleration) floatAppend(packet, &offset, value);
      }
    }
    if (hasSemg) {
      packetHeaderAppend(packet, &offset, 1, SEMG_PACKET_SIZE, semgBatch.ts,
                         semgBatch.i, SEMG_SAMPLE_BATCH_SAMPLE_SIZE, SAMPLE_SEMG_F);
      for (uint16_t value : semgBatch.samples) littleEndianAppend(packet, &offset, value, 2);
    }
    if (sendUdp(UdpMessage::Data, receiverId, packet, offset) && hasImu) {
      ++imuBatchSent;
    }
  }
}

// Called only before either timer has successfully started.
void cleanupStartup() {
  if (sampleSemgTimerHandle) esp_timer_delete(sampleSemgTimerHandle);
  if (sampleImuTimerHandle) esp_timer_delete(sampleImuTimerHandle);
  if (sampleSemgHandle) vTaskDelete(sampleSemgHandle);
  if (sampleImuHandle) vTaskDelete(sampleImuHandle);
  if (writeSampleBatchQueuesHandle) vTaskDelete(writeSampleBatchQueuesHandle);
  if (semgSampleBatchQueueHandle) vQueueDelete(semgSampleBatchQueueHandle);
  if (imuSampleBatchQueueHandle) vQueueDelete(imuSampleBatchQueueHandle);
  WiFi.mode(WIFI_OFF);
}

// Shared I2C initialization and bus sweep helper for magnetometer and IMU.
bool i2cInitialized = false;

bool initI2C() {
  if (i2cInitialized) return true;
  // Start at 10kHz like the known-working sketch, then move to 100kHz
  // once sensors are verified.
  const bool wireOk = Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN, 10000);
  Serial.printf("[I2C] Wire.begin(GPIO%d, GPIO%d)=%d\n", I2C_SDA_PIN, I2C_SCL_PIN, wireOk);
  if (!wireOk) return false;
  Wire.setTimeOut(50);
  i2cInitialized = true;
  return true;
}

const char* identifyI2CAddress(uint8_t addr) {
  switch (addr) {
    case 0x30: return "MMC5983MA / MMC5603NJ magnetometer";
    case 0x6A:
    case 0x6B: return "LSM6-family IMU";
    case 0x0C: return "AK09918 / AK8963 magnetometer";
    case 0x0D: return "QMC5883L magnetometer";
    case 0x10:
    case 0x11:
    case 0x12:
    case 0x13: return "BMM150 magnetometer";
    case 0x1C:
    case 0x1E: return "LIS3MDL / HMC5883L magnetometer";
    default:   return "Unknown I2C device";
  }
}

size_t scanI2CBus(uint8_t* foundAddrs, size_t maxFound) {
  size_t foundCount = 0;
  bool sawBusTimeout = false;
  Serial.println("[I2C SCAN] Sweeping 7-bit addresses 0x01..0x7F...");
  for (uint8_t addr = 0x01; addr <= 0x7F; ++addr) {
    Wire.beginTransmission(addr);
    const uint8_t err = Wire.endTransmission(true);
    if (err == 0) {
      Serial.printf("[I2C SCAN] ACK at 0x%02X (%s)\n", addr, identifyI2CAddress(addr));
      if (foundCount < maxFound) {
        foundAddrs[foundCount] = addr;
      }
      ++foundCount;
    } else if (err == 5 && !sawBusTimeout) {
      sawBusTimeout = true;
      Serial.printf("[I2C SCAN] Bus timeout at 0x%02X (check SDA/SCL pull-ups or stuck line)\n", addr);
    }
  }
  if (foundCount == 0) {
    Serial.println("[I2C SCAN] No I2C devices responded anywhere on 0x01..0x7F");
  } else {
    Serial.printf("[I2C SCAN] Sweep complete: %u device(s) responded\n",
                  static_cast<unsigned>(foundCount));
  }
  return foundCount;
}

// Raw-register I2C driver adapted from the tested sketch_nov22a.ino.
// Avoids failing Adafruit_LSM6DSO32::begin_I2C() chip-ID checks on a board
// whose exact LSM6-family variant has not yet been confirmed.
uint8_t imuAddress = 0;
uint8_t imuWhoAmI = 0;

bool imuReadRegisters(uint8_t firstReg, uint8_t* data, size_t count) {
  if (imuAddress == 0) return false;
  Wire.beginTransmission(imuAddress);
  Wire.write(firstReg);
  if (Wire.endTransmission(false) != 0) return false;
  return Wire.requestFrom(imuAddress, count) == count &&
         Wire.readBytes(data, count) == count;
}

bool imuWriteRegister(uint8_t reg, uint8_t value) {
  if (imuAddress == 0) return false;
  Wire.beginTransmission(imuAddress);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

int16_t imuSigned16(const uint8_t* bytes) {
  return static_cast<int16_t>(uint16_t(bytes[0]) | (uint16_t(bytes[1]) << 8));
}

bool readImu(float accelMps2[3], float gyroDps[3]) {
  uint8_t bytes[12]; // 3 gyro XYZ pairs, then 3 accel XYZ pairs.
  if (!imuReadRegisters(IMU_OUTX_L_G, bytes, sizeof(bytes))) return false;
  for (int i = 0; i < 3; ++i) {
    gyroDps[i] = imuSigned16(bytes + i * 2) * GYRO_DPS_PER_COUNT;
    accelMps2[i] = imuSigned16(bytes + 6 + i * 2) * accelGPerCount * GRAVITY_M_S2;
  }
  return true;
}

bool beginImu() {
  if (!initI2C()) return false;
  for (int attempt = 1; attempt <= 10; ++attempt) {
    constexpr uint8_t addresses[] = {0x6A, 0x6B};
    for (uint8_t addr : addresses) {
      imuAddress = addr;
      uint8_t id = 0;
      if (!imuReadRegisters(IMU_WHO_AM_I, &id, 1)) {
        Serial.printf("[IMU] No I2C response at 0x%02X (attempt %d)\n", addr, attempt);
        continue;
      }
      Serial.printf("[IMU] I2C 0x%02X WHO_AM_I=0x%02X\n", addr, id);
      // Known-working diagnostic accepts this family of chip IDs.
      if (id != 0x69 && id != 0x6A && id != 0x6B && id != 0x6C) {
        Serial.printf("[IMU] Unsupported WHO_AM_I 0x%02X at 0x%02X\n", id, addr);
        continue;
      }
      if (!imuWriteRegister(IMU_CTRL3_C, 0x44) ||
          !imuWriteRegister(IMU_CTRL1_XL, 0x40) ||
          !imuWriteRegister(IMU_CTRL2_G, 0x40)) {
        Serial.printf("[IMU] Register configuration failed at 0x%02X\n", addr);
        continue;
      }
      imuWhoAmI = id;
      Wire.setClock(100000);
      Serial.printf("[IMU] configured address=0x%02X ID=0x%02X, 104Hz +/-250dps\n", addr, id);
      return true;
    }
    imuAddress = 0;
    Serial.printf("[IMU] init retry %d/10\n", attempt);
    delay(200);
  }
  imuAddress = 0;
  return false;
}

// Raw-register I2C driver for MMC5983MA 3-axis magnetometer.
uint8_t magAddress = 0;
uint8_t magProductId = 0;

bool magReadRegisters(uint8_t firstReg, uint8_t* data, size_t count) {
  if (magAddress == 0) return false;
  // Try standard repeated-START first, then fall back to STOP + START.
  Wire.beginTransmission(magAddress);
  Wire.write(firstReg);
  if (Wire.endTransmission(false) != 0) {
    Wire.beginTransmission(magAddress);
    Wire.write(firstReg);
    if (Wire.endTransmission(true) != 0) return false;
  }
  return Wire.requestFrom(magAddress, count) == count &&
         Wire.readBytes(data, count) == count;
}

bool magWriteRegister(uint8_t reg, uint8_t value) {
  if (magAddress == 0) return false;
  Wire.beginTransmission(magAddress);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool readMag(float magUt[3]) {
  uint8_t status = 0;
  if (!magReadRegisters(MAG_STATUS_REG, &status, 1) || !(status & MAG_MEAS_DONE))
    return false;
  uint8_t bytes[7];
  if (!magReadRegisters(MAG_XOUT0, bytes, sizeof(bytes))) return false;
  if (!magWriteRegister(MAG_STATUS_REG, MAG_MEAS_DONE)) return false;

  float centered[3];
  for (int axis = 0; axis < 3; ++axis) {
    const int32_t counts = (int32_t(bytes[2 * axis]) << 10) |
                           (int32_t(bytes[2 * axis + 1]) << 2) |
                           ((bytes[6] >> (6 - 2 * axis)) & 0x03);
    centered[axis] = (counts - MAG_ZERO_COUNT) * MAG_UT_PER_COUNT -
                     MAG_BIAS_UT[axis];
  }

  for (int axis = 0; axis < 3; ++axis) {
    const float* row = MAG_CORRECTION[MAG_AXIS_FOR_IMU[axis]];
    magUt[axis] = MAG_SIGN_FOR_IMU[axis] *
                  (row[0] * centered[0] + row[1] * centered[1] +
                   row[2] * centered[2]);
  }
  return true;
}

bool beginMag() {
  if (!initI2C()) return false;

  uint8_t scannedAddrs[16] = {};
  const size_t scannedCount = scanI2CBus(scannedAddrs, 16);

  // Build candidate list: always try 0x30 first, then any non-IMU address seen on the bus.
  uint8_t candidates[17] = {MAG_I2C_ADDR};
  size_t candidateCount = 1;
  for (size_t i = 0; i < scannedCount && i < 16; ++i) {
    const uint8_t addr = scannedAddrs[i];
    if (addr == MAG_I2C_ADDR || addr == 0x6A || addr == 0x6B) continue;
    candidates[candidateCount++] = addr;
  }

  for (int attempt = 1; attempt <= 5; ++attempt) {
    for (size_t c = 0; c < candidateCount; ++c) {
      const uint8_t addr = candidates[c];
      magAddress = addr;
      uint8_t id = 0;
      if (!magReadRegisters(MAG_PRODUCT_ID_REG, &id, 1)) {
        Serial.printf("[MAG] No register read response at 0x%02X (attempt %d)\n", addr, attempt);
        continue;
      }
      Serial.printf("[MAG] I2C 0x%02X Product_ID1 (0x2F)=0x%02X\n", addr, id);
      if (id == MAG_EXPECTED_ID) {
        Wire.setClock(100000);
        if (!magWriteRegister(MAG_CTRL2, 0) ||
            !magWriteRegister(MAG_CTRL1, MAG_BW_200_HZ) ||
            !magWriteRegister(MAG_STATUS_REG, MAG_MEAS_DONE) ||
            !magWriteRegister(MAG_CTRL0, MAG_AUTO_SET_RESET) ||
            !magWriteRegister(MAG_CTRL2, MAG_CONTINUOUS_200_HZ)) {
          Serial.println("[MAG] Continuous mode configuration failed");
          continue;
        }
        delay(20);
        float magUt[3];
        if (!readMag(magUt)) {
          Serial.println("[MAG] No magnetic measurement after configuration");
          continue;
        }
        magProductId = id;
        Serial.printf("[MAG] Initial field (uT): %.1f, %.1f, %.1f\n",
                      magUt[0], magUt[1], magUt[2]);
        Serial.printf("[MAG] Found MMC5983MA at address=0x%02X Product_ID1=0x%02X\n",
                      magAddress, magProductId);
        return true;
      }
      Serial.printf("[MAG] Unexpected Product_ID1 0x%02X at 0x%02X (expected 0x%02X)\n",
                    id, addr, MAG_EXPECTED_ID);
    }
    magAddress = 0;
    Serial.printf("[MAG] init retry %d/5\n", attempt);
    delay(200);
  }
  magAddress = 0;
  return false;
}

void setup() {
  pinMode(BOOT_LED, OUTPUT);
  digitalWrite(BOOT_LED, HIGH);
  Serial.println("[BOOT] LED pin test");
  delay(300);
  digitalWrite(BOOT_LED, LOW);

  pinMode(DEBUG_LED, OUTPUT);
  digitalWrite(DEBUG_LED, HIGH);
  Serial.println("[BOOT] DEBUG pin Test");
  delay(300);
  digitalWrite(DEBUG_LED, LOW);

  // pinMode(IMU_CS_PIN, OUTPUT);
  // digitalWrite(IMU_CS_PIN, HIGH); // Force the IMU to I2C mode
  
  if (MATCH_WORKING_GPIO9) {
    pinMode(WORKING_GPIO9_PIN, OUTPUT);
    digitalWrite(WORKING_GPIO9_PIN, LOW);
  }

  Serial.begin(115200);
  analogReadResolution(12);

  analogSetPinAttenuation(SEMG_GPIO_PIN, ADC_11db);
  Serial.println("[BOOT] starting merged Climbtrics firmware");
  Serial.printf("[BOOT] GPIO8=HIGH GPIO9=%s\n", MATCH_WORKING_GPIO9 ? "LOW" : "unchanged");

#if !SAMPLE_IMU_READ_PLACEHOLDER
  delay(100);
  Serial.println("[MAG] Sweeping I2C bus and probing magnetometer...");
  if (!beginMag()) {
    Serial.println("[MAG] NXP fusion requires a working MMC5983MA");
    error();
    return;
  } else {
    Serial.printf("[MAG] Magnetometer ready (addr=0x%02X, ID=0x%02X)\n",
                  magAddress, magProductId);
  }

  Serial.println("[IMU] Probing LSM6-family IMU at 0x6A / 0x6B...");

  delay(100);
  if (!beginImu()) {
    Serial.println("[IMU] No supported LSM6-family IMU at 0x6A or 0x6B");
    error();
    return;
  }
  
  Serial.println("[IMU] Hold still for gyro bias calibration (2 seconds)...");
  delay(2000);
  constexpr size_t CALIBRATION_SAMPLES = 200;
  float gravitySum = 0;
  for (size_t i = 0; i < CALIBRATION_SAMPLES; ++i) {
    float accel[3], gyro[3];
    if (!readImu(accel, gyro)) {
      Serial.println("[IMU] Calibration read failed");
      error();
      return;
    }
    gravitySum += sqrtf(accel[0]*accel[0] + accel[1]*accel[1] + accel[2]*accel[2]);
    gyroBias[0] += gyro[0];
    gyroBias[1] += gyro[1];
    gyroBias[2] += gyro[2];
    delay(10);
  }
  for (float &bias : gyroBias) bias /= CALIBRATION_SAMPLES;
  Serial.printf("[IMU] gyro bias deg/s: %.5f, %.5f, %.5f\n",
                gyroBias[0], gyroBias[1], gyroBias[2]);
  // The accepted IMUs share register addresses. FS_XL=00 gives +/-4 g
  // on the DSO32 and +/-2 g on standard-range variants. At rest the
  // latter reads about 2 g using the provisional DSO32 sensitivity.
  float gravityG = gravitySum / (CALIBRATION_SAMPLES * GRAVITY_M_S2);
  if (gravityG >= 1.8f && gravityG <= 2.2f) {
    accelGPerCount *= 0.5f;
    gravityG *= 0.5f;
  }
  if (fabsf(gravityG - 1.0f) > 0.1f) {
    Serial.printf("[IMU] Unexpected stationary reading %.3f g. Hold still and restart.\n", gravityG);
    return;
  }
  Serial.printf("[IMU] Stationary %.3f g, sensitivity %.6f g/count\n", gravityG, accelGPerCount);
  filter.begin(SAMPLE_IMU_F);
  Serial.println("[IMU] NXP 9-axis fusion initialized");
#endif
  if (!startWifi()) {
    WiFi.mode(WIFI_OFF);
    error();
    return;
  }
  // One pending batch per stream. Acquisition replaces it while the radio is busy.
  semgSampleBatchQueueHandle = xQueueCreate(1, sizeof(SemgSampleBatch));
  imuSampleBatchQueueHandle = xQueueCreate(1, sizeof(ImuSampleBatch));
  if (!semgSampleBatchQueueHandle || !imuSampleBatchQueueHandle ||
      xTaskCreate(writeSampleBatchQueuesCode, "writeBatches", 8192, nullptr, 1,
                  &writeSampleBatchQueuesHandle) != pdPASS ||
      xTaskCreate(sampleSemgCode, "sampleSemg", 2048, nullptr, 3,
                  &sampleSemgHandle) != pdPASS ||
      xTaskCreate(sampleImuCode, "sampleImu", 8192, nullptr, 2,
                  &sampleImuHandle) != pdPASS) {
    cleanupStartup();
    error();
    return;
  }
  esp_timer_create_args_t semgTimerArgs = {};
  semgTimerArgs.callback = [](void*) { xTaskNotifyGive(sampleSemgHandle); };
  semgTimerArgs.dispatch_method = ESP_TIMER_TASK;
  semgTimerArgs.name = "sampleSemg";
  esp_timer_create_args_t imuTimerArgs = {};
  imuTimerArgs.callback = [](void*) { ++imuTimerTicks; xTaskNotifyGive(sampleImuHandle); };
  imuTimerArgs.dispatch_method = ESP_TIMER_TASK;
  imuTimerArgs.name = "sampleImu";
  if (esp_timer_create(&semgTimerArgs, &sampleSemgTimerHandle) != ESP_OK ||
      esp_timer_create(&imuTimerArgs, &sampleImuTimerHandle) != ESP_OK) {
    cleanupStartup();
    error();
    return;
  }
  if (esp_timer_start_periodic(sampleSemgTimerHandle, sampleSemgT) != ESP_OK ||
      esp_timer_start_periodic(sampleImuTimerHandle, sampleImuT) != ESP_OK) {
    // Keep task handles alive if a callback is already in flight. Acquisition
    // remains idle after the timers stop; avoids deleting a callback's target.
    esp_timer_stop(sampleSemgTimerHandle);
    esp_timer_stop(sampleImuTimerHandle);
    error();
  }
}

void loop() {
  static unsigned long lastPrint = 0;

  if (millis() - lastPrint >= 2000) {
    lastPrint = millis();

    Serial.printf("[WiFi] connected=%d channel=%d\n",
                  WiFi.status() == WL_CONNECTED, WiFi.channel());
    Serial.printf("[IMU] timer=%lu read_ok=%lu read_fail=%lu mag_fail=%lu "
                  "bad_q=%lu batches_queued=%lu batches_udp=%lu\n",
                  (unsigned long)imuTimerTicks.load(),
                  (unsigned long)imuReadOk.load(),
                  (unsigned long)imuReadFail.load(),
                  (unsigned long)magReadFail.load(),
                  (unsigned long)imuQuatReject.load(),
                  (unsigned long)imuBatchQueued.load(),
                  (unsigned long)imuBatchSent.load());
  }

  delay(100);
}
