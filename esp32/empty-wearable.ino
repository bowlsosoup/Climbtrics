#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <atomic>

// ================= CONFIGURATION =================

#define DEVICE_NAME "climbtrics-imu-2"

#define ACCEL_SAMPLE_HZ 208
#define GYRO_SAMPLE_HZ 208
#define MAG_SAMPLE_HZ 10
#define SEMG_SAMPLE_HZ 208

#define BLE_SEND_INTERVAL_MS 50

#define SAMPLE_QUEUE_SIZE 512
#define BLE_MTU 185
#define MAX_BATCH_SAMPLES 10

#define SENSOR_CORE 1
#define BLE_CORE 0

#define SENSOR_PRIORITY 3
#define BLE_PRIORITY 2

// ================= BLE UUIDs =================

#define SERVICE_UUID "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
#define RX_UUID "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
#define TX_UUID "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

// ================= OBJECTS =================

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

// Same 16-byte sample format as original firmware.
struct __attribute__((packed)) SensorSample {
    uint8_t type;
    uint8_t reserved;
    uint32_t sequence;
    uint32_t timestampUs;
    int16_t x;
    int16_t y;
    int16_t z;
};

// Same 8-byte batch header.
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
        startRequested.store(false);
        stopRequested.store(false);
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

// ================= RANDOM SAMPLE GENERATION =================

void queueRandomSample(uint8_t type, uint32_t timestamp) {

    SensorSample sample = {};

    sample.type = type;
    sample.reserved = 0;

    sample.sequence = sequenceNumber.fetch_add(1);
    sample.timestampUs = timestamp;

    // Random values in the same int16 fields as real data.
    if (type == 3) {
        // Simulated 12-bit sEMG ADC value.
        sample.x = random(0, 4096);
        sample.y = 0;
        sample.z = 0;
    } else {
        sample.x = random(-10000, 10001);
        sample.y = random(-10000, 10001);
        sample.z = random(-10000, 10001);
    }

    if (xQueueSend(sampleQueue, &sample, 0) != pdTRUE) {
        droppedSamples.fetch_add(1);
    }
}

// ================= SIMULATED SENSOR TASK =================

void sensorTask(void *parameter) {

    const uint32_t accelPeriod =
        1000000UL / ACCEL_SAMPLE_HZ;

    const uint32_t gyroPeriod =
        1000000UL / GYRO_SAMPLE_HZ;

    const uint32_t magPeriod =
        1000000UL / MAG_SAMPLE_HZ;

    const uint32_t semgPeriod =
        1000000UL / SEMG_SAMPLE_HZ;

    uint32_t lastAccel = micros();
    uint32_t lastGyro = lastAccel;
    uint32_t lastMag = lastAccel;
    uint32_t lastSemg = lastAccel;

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
            lastSemg = now;
            wasStreaming = true;
        }

        uint32_t timestamp =
            now - recordingStartUs.load();

        if ((uint32_t)(now - lastAccel) >= accelPeriod) {
            queueRandomSample(0, timestamp);
            lastAccel = now;
        }

        if ((uint32_t)(now - lastGyro) >= gyroPeriod) {
            queueRandomSample(1, timestamp);
            lastGyro = now;
        }

        if ((uint32_t)(now - lastMag) >= magPeriod) {
            queueRandomSample(2, timestamp);
            lastMag = now;
        }

        if ((uint32_t)(now - lastSemg) >= semgPeriod) {
            queueRandomSample(3, timestamp);
            lastSemg = now;
        }

        vTaskDelay(1);
    }
}

// ================= BLE BATCH TRANSMISSION =================

uint8_t sendBatch(uint8_t maxSamples) {

    if (!connected.load() || !streaming.load()) {
        return 0;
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

    if (count == 0) return 0;

    BatchHeader header = {};

    header.version = 1;
    header.sampleCount = count;
    header.batchSequence = batchSequence++;
    header.batchTimestampUs =
        micros() - recordingStartUs.load();

    memcpy(batchBuffer, &header, sizeof(header));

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

    return count;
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

        // Send every 50 ms.
        if ((xTaskGetTickCount() - lastSend) <
            pdMS_TO_TICKS(BLE_SEND_INTERVAL_MS)) {

            vTaskDelay(1);
            continue;
        }

        lastSend = xTaskGetTickCount();

        // Maximum characteristic value size is MTU - 3.
        uint16_t mtu = BLEDevice::getMTU();

        size_t payloadLimit =
            (mtu > 3) ? (mtu - 3) : 20;

        if (payloadLimit > sizeof(batchBuffer)) {
            payloadLimit = sizeof(batchBuffer);
        }

        if (payloadLimit <
            sizeof(BatchHeader) + sizeof(SensorSample)) {
            Serial.println("BLE MTU too small");
            continue;
        }

        uint8_t maxSamples =
            (payloadLimit - sizeof(BatchHeader)) /
            sizeof(SensorSample);

        if (maxSamples > MAX_BATCH_SAMPLES) {
            maxSamples = MAX_BATCH_SAMPLES;
        }

        // Send all samples accumulated before this interval.
        UBaseType_t remaining =
            uxQueueMessagesWaiting(sampleQueue);

        while (
            remaining > 0 &&
            connected.load() &&
            streaming.load()
        ) {

            uint8_t count =
                (remaining < maxSamples)
                    ? remaining
                    : maxSamples;

            uint8_t sent = sendBatch(count);

            if (sent == 0) break;

            remaining -= sent;

            vTaskDelay(pdMS_TO_TICKS(3));
        }
    }
}

// ================= SETUP =================

void setup() {

    Serial.begin(115200);

    // Seed random number generator.
    randomSeed(esp_random());

    sampleQueue = xQueueCreate(
        SAMPLE_QUEUE_SIZE,
        sizeof(SensorSample)
    );

    if (sampleQueue == nullptr) {
        Serial.println("Queue allocation failed");
        while (true) delay(1000);
    }

    // BLE setup
    BLEDevice::init(DEVICE_NAME);
    BLEDevice::setMTU(BLE_MTU);

    BLEServer *server =
        BLEDevice::createServer();

    server->setCallbacks(new ServerCallbacks());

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

    rx->setCallbacks(new ReceiveCallbacks());

    service->start();

    BLEAdvertising *advertising =
        BLEDevice::getAdvertising();

    advertising->addServiceUUID(SERVICE_UUID);
    advertising->setScanResponse(true);
    advertising->start();

    // FreeRTOS tasks
    BaseType_t sensorOK = xTaskCreatePinnedToCore(
        sensorTask,
        "SimulatedSensors",
        4096,
        NULL,
        SENSOR_PRIORITY,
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

    if (sensorOK != pdPASS || bleOK != pdPASS) {
        Serial.println("FreeRTOS task creation failed");
        while (true) delay(1000);
    }

    Serial.println("Climbtrics simulated sensor ready");
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(1000));
}