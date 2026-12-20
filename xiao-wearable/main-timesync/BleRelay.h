#pragma once

#include <BLEClient.h>
#include <BLERemoteCharacteristic.h>
#include <BLERemoteService.h>
#include <BLEScan.h>

// Each downstream wearable supplies ordinary CLMB v1 frames. Forwarded CLMB
// v3 frames carry the original sensor kind in the low nibble, source number
// in the high nibble and a 32-bit reconnect epoch before the batch header.
constexpr size_t RELAY_FRAME_SIZE = 252;
constexpr size_t RELAY_OUTPUT_SIZE = 4 * RELAY_FRAME_SIZE;
constexpr uint32_t RELAY_REFRESH_MS = 60000;
constexpr uint32_t RELAY_SCAN_INTERVAL_MS = 6000;

struct RelayFrame {
  size_t length;
  uint8_t data[RELAY_FRAME_SIZE];
};

struct RelayPeer {
  const char* name;
  uint8_t number;
  QueueHandle_t batches[2] = {};
  BLEClient* client = nullptr;
  BLERemoteCharacteristic* clock = nullptr;
  uint8_t stream[RELAY_FRAME_SIZE] = {};
  size_t used = 0;
  uint32_t epoch = 0;
  uint32_t nextClock = 0;
  int64_t clockOffset = 0;
  portMUX_TYPE clockLock = portMUX_INITIALIZER_UNLOCKED;
  std::atomic<uint32_t> lastPacket{0};

  bool syncClock() {
    int64_t bestRtt = 100000;
    int64_t offset = 0;
    for (int i = 0; i < 3 && client->isConnected(); ++i) {
      const int64_t start = esp_timer_get_time();
      const String value = clock->readValue();
      const int64_t end = esp_timer_get_time();
      if (value.length() != sizeof(int64_t) || end - start >= bestRtt) continue;
      int64_t remote;
      memcpy(&remote, value.c_str(), sizeof(remote));
      if (remote < 0) continue;
      bestRtt = end - start;
      offset = start + bestRtt / 2 - remote;
    }
    if (bestRtt == 100000) return false;
    portENTER_CRITICAL(&clockLock);
    clockOffset = offset;
    portEXIT_CRITICAL(&clockLock);
    return true;
  }

  void consume(const uint8_t* data, size_t length) {
    constexpr size_t headerSize = 8;
    constexpr size_t epochSize = sizeof(epoch);
    constexpr size_t batchHeaderSize = 16;
    for (size_t i = 0; i < length; ++i) {
      stream[used++] = data[i];
      if (used <= 4 && memcmp(stream, "CLMB", used) != 0) {
        used = data[i] == 'C' ? 1 : 0;
        stream[0] = data[i];
        continue;
      }
      if (used < headerSize) continue;

      const uint8_t kind = stream[5];
      const uint16_t payloadSize = stream[6] | (stream[7] << 8);
      const size_t frameSize = headerSize + payloadSize;
      if (stream[4] != 1 || (kind != 1 && kind != 2) ||
          payloadSize <= batchHeaderSize || frameSize + epochSize > RELAY_FRAME_SIZE) {
        used = 0;
        continue;
      }
      if (used < frameSize) continue;
      used = 0;

      const uint16_t count = stream[20] | (stream[21] << 8);
      const uint16_t rate = stream[22] | (stream[23] << 8);
      if (count == 0 || rate == 0 || rate > 1000 ||
          payloadSize != batchHeaderSize + count * (kind == 1 ? 2 : 28)) continue;
      int64_t timestamp;
      memcpy(&timestamp, stream + headerSize, sizeof(timestamp));
      if (timestamp < 0) continue;
      portENTER_CRITICAL(&clockLock);
      const int64_t offset = clockOffset;
      portEXIT_CRITICAL(&clockLock);
      if (offset > 0 && timestamp > INT64_MAX - offset) continue;
      timestamp += offset;
      const int64_t arrival = esp_timer_get_time();
      if (timestamp < 0 || timestamp > arrival + 50000 || timestamp < arrival - 500000) continue;

      RelayFrame frame;
      frame.length = frameSize + epochSize;
      memcpy(frame.data, stream, headerSize);
      frame.data[4] = 3;
      frame.data[5] = (number << 4) | kind;
      frame.data[6] = static_cast<uint8_t>(payloadSize + epochSize);
      frame.data[7] = static_cast<uint8_t>((payloadSize + epochSize) >> 8);
      memcpy(frame.data + headerSize, &epoch, epochSize);
      memcpy(frame.data + headerSize + epochSize, stream + headerSize, payloadSize);
      memcpy(frame.data + headerSize + epochSize, &timestamp, sizeof(timestamp));
      lastPacket.store(millis());
      xQueueOverwrite(batches[kind - 1], &frame);
    }
  }

  bool connect(BLEAdvertisedDevice& device) {
    if (!client->connect(device.getAddress(), device.getAddressType(), 4000)) return false;
    client->setMTU(247);
    BLERemoteService* service = client->getService(BLE_SERVICE_UUID);
    clock = service ? service->getCharacteristic(BLE_CLOCK_UUID) : nullptr;
    auto* streamCharacteristic = service ? service->getCharacteristic(BLE_TX_UUID) : nullptr;
    if (!clock || !clock->canRead() || !streamCharacteristic ||
        !streamCharacteristic->canNotify() || !syncClock()) {
      client->disconnect();
      return false;
    }
    used = 0;
    ++epoch;
    for (QueueHandle_t queue : batches) xQueueReset(queue);
    lastPacket.store(millis());
    nextClock = millis() + RELAY_REFRESH_MS;
    streamCharacteristic->registerForNotify(
        [this](BLERemoteCharacteristic*, uint8_t* data, size_t length, bool) {
          consume(data, length);
        });
    return client->isConnected();
  }
};

RelayPeer relayChildren[] = {{"climbtrics-imu-3", 3}, {"climbtrics-imu-4", 4}};

void relayTask(void*) {
  BLEScan* scan = BLEDevice::getScan();
  scan->setActiveScan(true);
  scan->setInterval(100);
  scan->setWindow(35);

  for (;;) {
    bool missing = false;
    for (RelayPeer& child : relayChildren) {
      if (!child.client->isConnected()) {
        missing = true;
      } else if (millis() - child.lastPacket.load() >= 3000) {
        Serial.printf("[relay] No telemetry from %s; reconnecting\n", child.name);
        child.client->disconnect();
      } else if (static_cast<int32_t>(millis() - child.nextClock) >= 0) {
        const bool synced = child.syncClock();
        child.nextClock = millis() + (synced ? RELAY_REFRESH_MS : 5000);
      }
    }

    if (missing) {
      BLEScanResults* results = scan->start(1, false);
      if (results) {
        for (auto& child : relayChildren) {
          if (child.client->isConnected()) continue;
          for (int i = 0; i < results->getCount(); ++i) {
            auto device = results->getDevice(i);
            if (device.getName() != child.name ||
                !device.isAdvertisingService(BLEUUID(BLE_SERVICE_UUID))) continue;
            const bool connected = child.connect(device);
            Serial.printf("[relay] %s %s\n", child.name, connected ? "subscribed" : "connection failed");
            break;
          }
        }
      }
      scan->clearResults();
    }
    vTaskDelay(pdMS_TO_TICKS(RELAY_SCAN_INTERVAL_MS));
  }
}

bool startRelay() {
  for (RelayPeer& child : relayChildren) {
    child.client = BLEDevice::createClient();
    if (!child.client) return false;
    for (QueueHandle_t& queue : child.batches) {
      queue = xQueueCreate(1, sizeof(RelayFrame));
      if (!queue) return false;
    }
  }
  return xTaskCreate(relayTask, "relay", 8192, nullptr, 1, nullptr) == pdPASS;
}

size_t appendRelayedFrames(uint8_t* packet, size_t offset, bool forward) {
  const int64_t now = esp_timer_get_time();
  for (const RelayPeer& child : relayChildren) {
    for (QueueHandle_t queue : child.batches) {
      RelayFrame frame;
      if (!queue || xQueueReceive(queue, &frame, 0) != pdTRUE || !forward) continue;
      int64_t timestamp;
      memcpy(&timestamp, frame.data + 12, sizeof(timestamp));
      if (timestamp < now - 250000) continue;
      memcpy(packet + offset, frame.data, frame.length);
      offset += frame.length;
    }
  }
  return offset;
}
