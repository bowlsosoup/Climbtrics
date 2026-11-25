#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLE2902.h>
#include <atomic>
#include <Wire.h>

#include <Adafruit_AHRS.h>
#include <Adafruit_LSM6DSO32.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <math.h>
#include <string.h>

// Set uniquely to climbtrics-imu-1 through climbtrics-imu-5 before each upload.
#define DEV_NAME "climbtrics-imu-1"
#define SEMG_GPIO_PIN 4

#define SAMPLE_SEMG_F 50
#define SAMPLE_SEMG_READ_PLACEHOLDER false
#define SEMG_SAMPLE_BATCH_SAMPLE_SIZE 5

// Hardware output data rates: use the Adafruit driver's enum constants.
#define IMU_ACCEL_GYRO_DATA_RATE LSM6DS_RATE_104_HZ
constexpr int I2C_SDA_PIN = 6; // XIAO ESP32-C3 D4
constexpr int I2C_SCL_PIN = 7; // XIAO ESP32-C3 D5

// Software fusion/sample frequency; batch transmissions occur at F / batch size.
#define SAMPLE_IMU_F 100
#ifndef SAMPLE_IMU_READ_PLACEHOLDER
#define SAMPLE_IMU_READ_PLACEHOLDER false
#endif
#define IMU_SAMPLE_BATCH_SAMPLE_SIZE 5
#define SAMPLE_BATCH_QUEUE_SIZE 16

static_assert(SAMPLE_SEMG_F > 0 && SAMPLE_SEMG_F <= 1000, "Invalid sEMG frequency");
static_assert(SAMPLE_IMU_F > 0 && SAMPLE_IMU_F <= 1000, "Invalid IMU frequency");
static_assert(SEMG_SAMPLE_BATCH_SAMPLE_SIZE > 0 && SEMG_SAMPLE_BATCH_SAMPLE_SIZE <= 32,
              "Use 1 to 32 sEMG samples per batch");
static_assert(IMU_SAMPLE_BATCH_SAMPLE_SIZE > 0 && IMU_SAMPLE_BATCH_SAMPLE_SIZE <= 32,
              "Use 1 to 32 IMU samples per batch");
static_assert(SAMPLE_BATCH_QUEUE_SIZE > 0, "Queues must hold at least one batch");
static_assert(sizeof(float) == 4, "Wire format requires 32-bit floats");

constexpr float GRAVITY_M_S2 = 9.80665f;
constexpr uint64_t sampleSemgT = 1'000'000 / SAMPLE_SEMG_F;
constexpr uint64_t sampleImuT = 1'000'000 / SAMPLE_IMU_F;

// Per-device calibration. Accel bias: m/s^2; gyro bias: rad/s.
// Raw acceleration transmitted below is untouched by these corrections.
constexpr float ACCEL_BIAS[3] = {};
constexpr float ACCEL_SCALE[3] = {1.0f, 1.0f, 1.0f};
float gyroBias[3] = {}; // Estimated at boot while sensor is stationary (rad/s).

struct SemgSampleBatch {
  int64_t ts;
  uint32_t i;
  uint16_t samples[SEMG_SAMPLE_BATCH_SAMPLE_SIZE];
};

struct ImuSample {
  float quaternion[4];   // W, X, Y, Z, Mahony 6-axis orientation
  float acceleration[3]; // Raw sensor X, Y, Z, m/s^2, INCLUDING gravity
};

struct ImuSampleBatch {
  int64_t ts;
  uint32_t i;
  ImuSample samples[IMU_SAMPLE_BATCH_SAMPLE_SIZE];
};

// Nordic UART service, TX notifications (peripheral -> central).
constexpr char BLE_SERVICE_UUID[] = "6e400001-b5a3-f393-e0a9-e50e24dcca9e";
constexpr char BLE_TX_UUID[] = "6e400003-b5a3-f393-e0a9-e50e24dcca9e";
BLEServer* bleServer = nullptr;
BLECharacteristic* bleTx = nullptr;
BLE2902* bleTxSubscription = nullptr;
std::atomic<bool> restartAdvertising{false};
std::atomic<uint32_t> bleSession{0};
Adafruit_LSM6DSO32 imu;
Adafruit_Mahony filter; // Accelerometer + gyroscope; yaw may drift

QueueHandle_t semgSampleBatchQueueHandle = nullptr;
QueueHandle_t imuSampleBatchQueueHandle = nullptr;
TaskHandle_t sampleSemgHandle = nullptr;
TaskHandle_t sampleImuHandle = nullptr;
TaskHandle_t writeSampleBatchQueuesHandle = nullptr;
esp_timer_handle_t sampleSemgTimerHandle = nullptr;
esp_timer_handle_t sampleImuTimerHandle = nullptr;

// Both queues share one writer so packets cannot interleave on the byte stream.
// Wire format (little-endian, no struct padding):
// "CLMB" | version:u8=1 | type:u8 (1=sEMG,2=IMU) | payload_bytes:u16
// payload: first_sample_ts_us:i64 | batch_index:u32 | count:u16 | rate_hz:u16
//          followed by count samples (u16 sEMG, or 7 float32 values for IMU).
constexpr size_t PACKET_HEADER_SIZE = 8;
constexpr size_t BATCH_HEADER_SIZE = 16;
constexpr size_t SEMG_PACKET_SIZE = PACKET_HEADER_SIZE + BATCH_HEADER_SIZE +
                                   2 * SEMG_SAMPLE_BATCH_SAMPLE_SIZE;
constexpr size_t IMU_PACKET_SIZE = PACKET_HEADER_SIZE + BATCH_HEADER_SIZE +
                                  28 * IMU_SAMPLE_BATCH_SAMPLE_SIZE;
constexpr size_t MAX_PACKET_SIZE = SEMG_PACKET_SIZE > IMU_PACKET_SIZE
                                      ? SEMG_PACKET_SIZE : IMU_PACKET_SIZE;

void error() {
  Serial.println("error");
}

class WearableServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer*) override {
    Serial.println("[BLE] Client connected");
  }

  void onDisconnect(BLEServer*) override {
    ++bleSession;
    restartAdvertising.store(true);

    Serial.println("[BLE] Client disconnected");
  }
};

class WearableTxCallbacks : public BLECharacteristicCallbacks {
  void onStatus(BLECharacteristic*, Status status, uint32_t) override {
    if (status != SUCCESS_NOTIFY) error();
  }
};

WearableServerCallbacks bleServerCallbacks;
WearableTxCallbacks bleTxCallbacks;

bool bleReady() {
  return bleServer && bleServer->getConnectedCount() > 0 &&
         bleTxSubscription->getNotifications();
}

// Preserve the CLMB byte stream across notification boundaries. The central
// must concatenate notifications and parse CLMB headers, not assume one batch
// per notification. MTU 23 works too, using 20-byte chunks.
void bleWritePacket(uint8_t* packet, size_t length) {
  const uint32_t session = bleSession.load();
  for (size_t offset = 0; offset < length;) {
    if (bleSession.load() != session || !bleReady()) return;
    const uint16_t mtu = bleServer->getPeerMTU(bleServer->getConnId());
    const size_t capacity = mtu > 3 ? mtu - 3 : 20;
    const size_t chunk = (length - offset < capacity) ? length - offset : capacity;
    bleTx->setValue(packet + offset, chunk);
    bleTx->notify();
    offset += chunk;
    // Yield to the BLE stack; acquisition continues in its own tasks.
    vTaskDelay(1);
  }
}

bool startBle() {
  BLEDevice::init(DEV_NAME);
  if (BLEDevice::setMTU(247) != ESP_OK) return false;
  bleServer = BLEDevice::createServer();
  if (!bleServer) return false;
  bleServer->setCallbacks(&bleServerCallbacks);
  BLEService* service = bleServer->createService(BLE_SERVICE_UUID);
  if (!service) return false;
  bleTx = service->createCharacteristic(BLE_TX_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  if (!bleTx) return false;
  bleTx->setCallbacks(&bleTxCallbacks);
  bleTxSubscription = new BLE2902();
  bleTx->addDescriptor(bleTxSubscription);
  service->start();
  BLEAdvertising* advertising = BLEDevice::getAdvertising();
  advertising->addServiceUUID(BLE_SERVICE_UUID);
  advertising->setScanResponse(true); // Device name fits in the scan response.
  return advertising->start();
}

void littleEndianAppend(uint8_t* packet, size_t* offset, uint64_t value, size_t bytes) {
  for (size_t i = 0; i < bytes; ++i) {
    packet[(*offset)++] = static_cast<uint8_t>(value);
    value >>= 8;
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
  memcpy(packet, "CLMB", 4);
  *offset = 4;
  packet[(*offset)++] = 1;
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
      if (xQueueSend(semgSampleBatchQueueHandle, &batch, 0) == pdPASS) {
        xTaskNotifyGive(writeSampleBatchQueuesHandle);
      } else {
        error(); // Drop this batch without blocking acquisition.
      }
      sampleI = 0;
    }
  }
}

void sampleImuCode(void*) {
  ImuSampleBatch batch = {};
  size_t sampleI = 0;
  uint32_t nextBatchI = 0;
  int64_t lastImuUpdateUs = 0;
  for (;;) {
    // Skip stale notifications instead of fabricating historical readings.
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    ImuSample sample = {};
#if SAMPLE_IMU_READ_PLACEHOLDER
    const int64_t timestamp = esp_timer_get_time();
    sample.quaternion[0] = 1.0f;
    sample.acceleration[2] = GRAVITY_M_S2;
#else
    sensors_event_t accel = {}, gyro = {}, temp = {};
    if (!imu.getEvent(&accel, &gyro, &temp)) {
      error();
      continue;
    }
    const int64_t timestamp = esp_timer_get_time();
    const float a[3] = {accel.acceleration.x, accel.acceleration.y, accel.acceleration.z};
    // Adafruit Mahony 6-axis fusion. Gyro in degrees/s; acceleration in
    // m/s^2 (normalized internally). Use actual elapsed time, not assumed 10ms.
    const float dt = lastImuUpdateUs == 0
        ? (1.0f / SAMPLE_IMU_F)
        : (timestamp - lastImuUpdateUs) * 1.0e-6f;
    lastImuUpdateUs = timestamp;
    if (dt <= 0.0f || dt > 0.1f) {
      // Skip large gaps rather than integrating an invalid orientation step.
      continue;
    }
    filter.updateIMU((gyro.gyro.x - gyroBias[0]) * SENSORS_RADS_TO_DPS,
                     (gyro.gyro.y - gyroBias[1]) * SENSORS_RADS_TO_DPS,
                     (gyro.gyro.z - gyroBias[2]) * SENSORS_RADS_TO_DPS,
                     (a[0] - ACCEL_BIAS[0]) * ACCEL_SCALE[0],
                     (a[1] - ACCEL_BIAS[1]) * ACCEL_SCALE[1],
                     (a[2] - ACCEL_BIAS[2]) * ACCEL_SCALE[2], dt);

    filter.getQuaternion(&sample.quaternion[0], &sample.quaternion[1],
                         &sample.quaternion[2], &sample.quaternion[3]);
    bool valid = true;
    for (float value : sample.quaternion) {
      valid = valid && isfinite(value);
    }
    if (!valid) {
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
      if (xQueueSend(imuSampleBatchQueueHandle, &batch, 0) == pdPASS) {
        xTaskNotifyGive(writeSampleBatchQueuesHandle);
      } else {
        error();
      }
      sampleI = 0;
    }
  }
}

void writeSampleBatchQueuesCode(void*) {
  uint8_t packet[MAX_PACKET_SIZE];
  SemgSampleBatch semgBatch;
  ImuSampleBatch imuBatch;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    bool received;
    do {
      received = false;
      if (xQueueReceive(semgSampleBatchQueueHandle, &semgBatch, 0) == pdTRUE) {
        received = true;
        if (bleReady()) {
          size_t offset = 0;
          packetHeaderAppend(packet, &offset, 1, SEMG_PACKET_SIZE, semgBatch.ts,
                             semgBatch.i, SEMG_SAMPLE_BATCH_SAMPLE_SIZE, SAMPLE_SEMG_F);
          for (uint16_t value : semgBatch.samples) {
            littleEndianAppend(packet, &offset, value, 2);
          }
          bleWritePacket(packet, offset);
        }
      }
      if (xQueueReceive(imuSampleBatchQueueHandle, &imuBatch, 0) == pdTRUE) {
        received = true;
        if (bleReady()) {
          size_t offset = 0;
          packetHeaderAppend(packet, &offset, 2, IMU_PACKET_SIZE, imuBatch.ts,
                             imuBatch.i, IMU_SAMPLE_BATCH_SAMPLE_SIZE, SAMPLE_IMU_F);
          for (const ImuSample& sample : imuBatch.samples) {
            for (float value : sample.quaternion) floatAppend(packet, &offset, value);
            for (float value : sample.acceleration) floatAppend(packet, &offset, value);
          }
          bleWritePacket(packet, offset);
        }
      }
    } while (received);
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
  BLEDevice::deinit();
}

// Returns the address if a LSM6DSO32 responds with WHO_AM_I == 0x6C, else 0.
static uint8_t findImuAddress(TwoWire& wire) {
  const uint8_t candidates[] = {0x6A, 0x6B};
  for (uint8_t addr : candidates) {
    wire.beginTransmission(addr);
    wire.write(0x0F);                 // WHO_AM_I register
    if (wire.endTransmission(false) != 0) continue;
    if (wire.requestFrom(addr, (uint8_t)1) != 1) continue;
    uint8_t who = wire.read();
    if (who == 0x6C) {                // LSM6DSO32 WHO_AM_I
      return addr;
    }
  }
  return 0;
}

void i2cRecover() {
  pinMode(I2C_SDA_PIN, INPUT_PULLUP);
  pinMode(I2C_SCL_PIN, OUTPUT);
  for (int i = 0; i < 9 && digitalRead(I2C_SDA_PIN) == LOW; ++i) {
    digitalWrite(I2C_SCL_PIN, LOW);  delayMicroseconds(5);
    digitalWrite(I2C_SCL_PIN, HIGH); delayMicroseconds(5);
  }
}

bool beginImu() {
  for (int attempt = 0; attempt < 10; ++attempt) {
    Wire.end();
    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
    Wire.setClock(100000);
    Wire.setTimeOut(50);
    if (imu.begin_I2C(0x6A, &Wire) || imu.begin_I2C(0x6B, &Wire)) return true;
    Serial.printf("[IMU] init attempt %d failed, retrying\n", attempt + 1);
    delay(200);
  }
  return false;
}

void setup() {
  pinMode(8, OUTPUT);
  digitalWrite(8, HIGH);
  Serial.begin(115200);
  analogReadResolution(12);

  analogSetPinAttenuation(SEMG_GPIO_PIN, ADC_11db);
#if !SAMPLE_IMU_READ_PLACEHOLDER
  Serial.println("[IMU] Probing LSM6DSO32 at 0x6A / 0x6B...");

  delay(100);
  if (!beginImu()) {
    Serial.println("[IMU] LSM6DSO32 not found at 0x6A or 0x6B");
    error();
    return;
  }
  const uint8_t imuAddr = findImuAddress(Wire);
  Serial.printf("[IMU] Found LSM6DSO32 at 0x%02X\n", imuAddr);
  
  Serial.println("[IMU] Hold still for gyro bias calibration (2 seconds)...");
  delay(2000);
  constexpr size_t CALIBRATION_SAMPLES = 200;
  for (size_t i = 0; i < CALIBRATION_SAMPLES; ++i) {
    sensors_event_t accel = {}, gyro = {}, temp = {};
    if (!imu.getEvent(&accel, &gyro, &temp)) {
      Serial.println("[IMU] Calibration read failed");
      error();
      return;
    }
    gyroBias[0] += gyro.gyro.x;
    gyroBias[1] += gyro.gyro.y;
    gyroBias[2] += gyro.gyro.z;
    delay(10);
  }
  for (float &bias : gyroBias) bias /= CALIBRATION_SAMPLES;
  Serial.printf("[IMU] gyro bias rad/s: %.5f, %.5f, %.5f\n",
                gyroBias[0], gyroBias[1], gyroBias[2]);
  filter.begin(SAMPLE_IMU_F);
  Serial.println("[IMU] Mahony 6-axis fusion initialized");
#endif
  if (!startBle()) {
    BLEDevice::deinit();
    error();
    return;
  }
  semgSampleBatchQueueHandle = xQueueCreate(SAMPLE_BATCH_QUEUE_SIZE, sizeof(SemgSampleBatch));
  imuSampleBatchQueueHandle = xQueueCreate(SAMPLE_BATCH_QUEUE_SIZE, sizeof(ImuSampleBatch));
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
  imuTimerArgs.callback = [](void*) { xTaskNotifyGive(sampleImuHandle); };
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
  // setup() can return early if the IMU fails; never dereference BLE pointers.
  if (bleServer == nullptr || bleTxSubscription == nullptr) {
    delay(1000);
    return;
  }
  if (restartAdvertising.exchange(false)) {
    Serial.println("[BLE] Restarting advertising");

    if (!BLEDevice::getAdvertising()->start()) {
      error();
    }
  }

  static unsigned long lastPrint = 0;

  if (millis() - lastPrint >= 2000) {
    lastPrint = millis();

    Serial.printf(
      "[BLE] connected=%d notifications=%d session=%lu\n",
      bleServer->getConnectedCount(),
      bleTxSubscription->getNotifications(),
      (unsigned long)bleSession.load()
    );
  }

  delay(100);
}
