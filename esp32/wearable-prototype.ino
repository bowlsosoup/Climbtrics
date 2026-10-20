#include <Arduino.h>
#include <Adafruit_LSM6DS3TRC.h>
#include <Adafruit_LIS3MDL.h>
#include <Adafruit_Sensor.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <Wire.h>
#include <atomic>

// ================= CONFIGURATION =================

#define DEVICE_NAME "climbtrics-imu-1"

#define ACCEL_SAMPLE_HZ 208
#define GYRO_SAMPLE_HZ 208
#define MAG_SAMPLE_HZ 10
#define SEMG_SAMPLE_HZ 208

#define BLE_SEND_INTERVAL_MS 50

// ESP32-WROOM-32 ADC1 pin
#define SEMG_PIN 34

#define SAMPLE_QUEUE_SIZE 512
#define BLE_MTU 185

#define SENSOR_CORE 1
#define BLE_CORE 0

#define SENSOR_PRIORITY 3
#define SEMG_PRIORITY 4
#define BLE_PRIORITY 2

// Maximum samples in a BLE notification.
// Actual count is limited by negotiated MTU.
#define MAX_BATCH_SAMPLES 10

// ================= BLE UUIDs =================

#define SERVICE_UUID "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
#define RX_UUID "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
#define TX_UUID "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

// ================= OBJECTS =================

Adafruit_LSM6DS3TRC imu;
Adafruit_LIS3MDL magnetometer;

BLECharacteristic *tx = nullptr;
QueueHandle_t sampleQueue = nullptr;

std::atomic<bool> connected(false);
std::atomic<bool> streaming(false);
std::atomic<bool> startRequested(false);
std::atomic<bool> stopRequested(false);
std::atomic<bool> restartAdvertising(false);

std::atomic<uint32_t> sequenceNumber(0);
std::atomic<uint32_t> droppedSamples(0);
std::atomic<uint32_t> recordingStartUs(0);

uint16_t batchSequence = 0;

// ================= PACKET FORMAT =================

// 16-byte sample
struct __attribute__((packed)) SensorSample {
  uint8_t type;          // 0=Accel, 1=Gyro, 2=Mag, 3=SEMG
  uint8_t reserved;
  uint32_t sequence;
  uint32_t timestampUs;
  int16_t x;
  int16_t y;
  int16_t z;
};

// 8-byte batch header
struct __attribute__((packed)) BatchHeader {
  uint8_t version;
  uint8_t sampleCount;
  uint16_t batchSequence;
  uint32_t batchTimestampUs;
};

static_assert(sizeof(SensorSample) == 16,
              "SensorSample must be 16 bytes");

static_assert(sizeof(BatchHeader) == 8,
              "BatchHeader must be 8 bytes");

// Maximum buffer = 8 + 10 * 16 = 168 bytes
uint8_t batchBuffer[
  sizeof(BatchHeader) +
  MAX_BATCH_SAMPLES * sizeof(SensorSample)
];

// ================= BLE CALLBACKS =================

class ServerCallbacks : public BLEServerCallbacks {

  void onConnect(BLEServer *) override {
    connected.store(true);
  }

  void onDisconnect(BLEServer *) override {
    connected.store(false);
    streaming.store(false);
    restartAdvertising.store(true);
  }
};

class ReceiveCallbacks : public BLECharacteristicCallbacks {

  void onWrite(BLECharacteristic *characteristic) override {

    auto value = characteristic->getValue();

    if (value.isEmpty()) return;

    if (value[0] == 'r') {
      startRequested.store(true);
    }

    if (value[0] == 's') {
      stopRequested.store(true);
    }
  }
};

// ================= HELPERS =================

int16_t scaleValue(float value, float factor) {

  float scaled = value * factor;

  if (scaled > 32767.0f) scaled = 32767.0f;
  if (scaled < -32768.0f) scaled = -32768.0f;

  return (int16_t)lroundf(scaled);
}

void queueSample(
  uint8_t type,
  uint32_t timestamp,
  int16_t x,
  int16_t y,
  int16_t z
) {

  SensorSample sample = {};

  sample.type = type;
  sample.sequence = sequenceNumber.fetch_add(1);
  sample.timestampUs = timestamp;
  sample.x = x;
  sample.y = y;
  sample.z = z;

  if (xQueueSend(sampleQueue, &sample, 0) != pdTRUE) {
    droppedSamples.fetch_add(1);
  }
}

// ================= IMU TASK =================

void sensorTask(void *parameter) {

  const uint32_t accelPeriod =
    1000000UL / ACCEL_SAMPLE_HZ;

  const uint32_t gyroPeriod =
    1000000UL / GYRO_SAMPLE_HZ;

  const uint32_t magPeriod =
    1000000UL / MAG_SAMPLE_HZ;

  uint32_t lastAccel = micros();
  uint32_t lastGyro = lastAccel;
  uint32_t lastMag = lastAccel;

  bool wasStreaming = false;

  while (true) {

    if (!streaming.load()) {
      wasStreaming = false;
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    uint32_t now = micros();

    if (!wasStreaming) {
      lastAccel = now;
      lastGyro = now;
      lastMag = now;
      wasStreaming = true;
    }

    bool readAccel =
      (uint32_t)(now - lastAccel) >= accelPeriod;

    bool readGyro =
      (uint32_t)(now - lastGyro) >= gyroPeriod;

    bool readMag =
      (uint32_t)(now - lastMag) >= magPeriod;

    // Accel + Gyro
    if (readAccel || readGyro) {

      sensors_event_t a, g, t;

      if (imu.getEvent(&a, &g, &t)) {

        uint32_t timestamp =
          now - recordingStartUs.load();

        if (readAccel) {
          queueSample(
            0,
            timestamp,
            scaleValue(a.acceleration.x, 100),
            scaleValue(a.acceleration.y, 100),
            scaleValue(a.acceleration.z, 100)
          );
        }

        if (readGyro) {
          queueSample(
            1,
            timestamp,
            scaleValue(g.gyro.x, 1000),
            scaleValue(g.gyro.y, 1000),
            scaleValue(g.gyro.z, 1000)
          );
        }
      }

      if (readAccel) lastAccel = now;
      if (readGyro) lastGyro = now;
    }

    // Magnetometer
    if (readMag) {

      sensors_event_t m;

      if (magnetometer.getEvent(&m)) {

        queueSample(
          2,
          now - recordingStartUs.load(),
          scaleValue(m.magnetic.x, 10),
          scaleValue(m.magnetic.y, 10),
          scaleValue(m.magnetic.z, 10)
        );
      }

      lastMag = now;
    }

    vTaskDelay(1);
  }
}

// ================= SEMG TASK =================

void semgTask(void *parameter) {

  const uint32_t semgPeriod =
    1000000UL / SEMG_SAMPLE_HZ;

  uint32_t lastSample = micros();
  bool wasStreaming = false;

  while (true) {

    if (!streaming.load()) {
      wasStreaming = false;
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    uint32_t now = micros();

    if (!wasStreaming) {
      lastSample = now;
      wasStreaming = true;
    }

    if ((uint32_t)(now - lastSample) >= semgPeriod) {

      lastSample = now;

      uint16_t emg = analogRead(SEMG_PIN);

      queueSample(
        3,
        now - recordingStartUs.load(),
        (int16_t)emg,
        0,
        0
      );
    }

    vTaskDelay(1);
  }
}

// ================= BLE BATCH TRANSMISSION =================

void sendBatch(uint8_t maxSamples) {

  if (!connected.load() || !streaming.load()) {
    return;
  }

  if (maxSamples == 0) {
    return;
  }

  SensorSample samples[MAX_BATCH_SAMPLES];

  uint8_t count = 0;

  while (count < maxSamples) {

    if (xQueueReceive(
          sampleQueue,
          &samples[count],
          0
        ) != pdTRUE) {
      break;
    }

    count++;
  }

  if (count == 0) {
    return;
  }

  BatchHeader header = {};

  header.version = 1;
  header.sampleCount = count;
  header.batchSequence = batchSequence++;
  header.batchTimestampUs =
    micros() - recordingStartUs.load();

  memcpy(
    batchBuffer,
    &header,
    sizeof(header)
  );

  memcpy(
    batchBuffer + sizeof(header),
    samples,
    count * sizeof(SensorSample)
  );

  size_t packetSize =
    sizeof(header) +
    count * sizeof(SensorSample);

  tx->setValue(batchBuffer, packetSize);
  tx->notify();
}

// ================= BLE TASK =================

void bleTask(void *parameter) {

  TickType_t lastSend = xTaskGetTickCount();

  while (true) {

    if (restartAdvertising.exchange(false)) {

      streaming.store(false);

      vTaskDelay(pdMS_TO_TICKS(500));

      BLEDevice::startAdvertising();
    }

    if (!connected.load()) {

      streaming.store(false);

      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    // Start recording
    if (startRequested.exchange(false)) {

      streaming.store(false);

      vTaskDelay(pdMS_TO_TICKS(30));

      xQueueReset(sampleQueue);

      sequenceNumber.store(0);
      droppedSamples.store(0);
      batchSequence = 0;

      recordingStartUs.store(micros());

      lastSend = xTaskGetTickCount();

      streaming.store(true);
    }

    // Stop recording
    if (stopRequested.exchange(false)) {
      streaming.store(false);
    }

    if (!streaming.load()) {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    // Wait for next transmission interval
    if ((xTaskGetTickCount() - lastSend) <
        pdMS_TO_TICKS(BLE_SEND_INTERVAL_MS)) {

      vTaskDelay(1);
      continue;
    }

    lastSend = xTaskGetTickCount();

    // Negotiated ATT MTU, not merely requested MTU.
    uint16_t mtu = BLEDevice::getMTU();

    // ATT notifications allow MTU - 3 bytes.
    size_t payloadLimit =
      (mtu > 3) ? (mtu - 3) : 20;

    if (payloadLimit >
        sizeof(batchBuffer)) {
      payloadLimit = sizeof(batchBuffer);
    }

    if (payloadLimit <
        sizeof(BatchHeader) + sizeof(SensorSample)) {
      Serial.println("BLE MTU too small for batch");
      continue;
    }

    uint8_t maxSamples =
      (payloadLimit - sizeof(BatchHeader)) /
      sizeof(SensorSample);

    if (maxSamples > MAX_BATCH_SAMPLES) {
      maxSamples = MAX_BATCH_SAMPLES;
    }

    // Snapshot queue depth so newly arriving samples
    // are handled in the next transmission interval.
    UBaseType_t remaining =
      uxQueueMessagesWaiting(sampleQueue);

    while (remaining > 0 &&
           connected.load() &&
           streaming.load()) {

      uint8_t count =
        (remaining < maxSamples)
          ? remaining
          : maxSamples;

      sendBatch(count);

      remaining -= count;

      // Allow BLE stack to process notifications.
      vTaskDelay(pdMS_TO_TICKS(3));
    }
  }
}

// ================= SETUP =================

void setup() {

  Serial.begin(115200);

  // MyoWare ENV
  pinMode(SEMG_PIN, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(SEMG_PIN, ADC_11db);

  // I2C
  Wire.begin(21, 22);
  Wire.setClock(400000);

  // IMU
  bool ok = imu.begin_I2C(0x6A, &Wire);

  if (!ok) {
    ok = imu.begin_I2C(0x6B, &Wire);
  }

  if (!ok) {
    Serial.println("IMU not detected");
    while (true) delay(1000);
  }

  imu.setAccelRange(LSM6DS_ACCEL_RANGE_4_G);
  imu.setAccelDataRate(LSM6DS_RATE_104_HZ);

  imu.setGyroRange(LSM6DS_GYRO_RANGE_2000_DPS);
  imu.setGyroDataRate(LSM6DS_RATE_104_HZ);

  // Magnetometer
  bool magOk =
    magnetometer.begin_I2C(0x1C, &Wire);

  if (!magOk) {
    magOk =
      magnetometer.begin_I2C(0x1E, &Wire);
  }

  if (!magOk) {
    Serial.println("Magnetometer not detected");
    while (true) delay(1000);
  }

  magnetometer.setPerformanceMode(
    LIS3MDL_ULTRAHIGHMODE
  );

  magnetometer.setDataRate(
    LIS3MDL_DATARATE_80_HZ
  );

  magnetometer.setRange(
    LIS3MDL_RANGE_4_GAUSS
  );

  magnetometer.setOperationMode(
    LIS3MDL_CONTINUOUSMODE
  );

  // Sample queue
  sampleQueue = xQueueCreate(
    SAMPLE_QUEUE_SIZE,
    sizeof(SensorSample)
  );

  if (sampleQueue == nullptr) {
    Serial.println("Queue allocation failed");
    while (true) delay(1000);
  }

  // BLE
  BLEDevice::init(DEVICE_NAME);
  BLEDevice::setMTU(BLE_MTU);

  BLEServer *server =
    BLEDevice::createServer();

  server->setCallbacks(
    new ServerCallbacks()
  );

  BLEService *service =
    server->createService(SERVICE_UUID);

  tx = service->createCharacteristic(
    TX_UUID,
    BLECharacteristic::PROPERTY_NOTIFY
  );

  tx->addDescriptor(new BLE2902());

  BLECharacteristic *rx =
    service->createCharacteristic(
      RX_UUID,
      BLECharacteristic::PROPERTY_WRITE
  );

  rx->setCallbacks(
    new ReceiveCallbacks()
  );

  service->start();

  BLEAdvertising *advertising =
    BLEDevice::getAdvertising();

  advertising->addServiceUUID(SERVICE_UUID);
  advertising->setScanResponse(true);
  advertising->start();

  // FreeRTOS tasks
  BaseType_t imuOK = xTaskCreatePinnedToCore(
    sensorTask,
    "SensorTask",
    8192,
    NULL,
    SENSOR_PRIORITY,
    NULL,
    SENSOR_CORE
  );

  BaseType_t emgOK = xTaskCreatePinnedToCore(
    semgTask,
    "SEMGTask",
    4096,
    NULL,
    SEMG_PRIORITY,
    NULL,
    SENSOR_CORE
  );

  BaseType_t bleOK = xTaskCreatePinnedToCore(
    bleTask,
    "BLETask",
    8192,
    NULL,
    BLE_PRIORITY,
    NULL,
    BLE_CORE
  );

  if (imuOK != pdPASS ||
      emgOK != pdPASS ||
      bleOK != pdPASS) {

    Serial.println("FreeRTOS task creation failed");

    while (true) delay(1000);
  }

  Serial.println("Climbtrics FreeRTOS ready");
}

void loop() {
  vTaskDelay(pdMS_TO_TICKS(1000));
}