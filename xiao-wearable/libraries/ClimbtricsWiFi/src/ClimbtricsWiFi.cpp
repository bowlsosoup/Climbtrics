#include "ClimbtricsWiFi.h"

#include <errno.h>
#include <ESPmDNS.h>
#include <esp_timer.h>
#include <lwip/sockets.h>

#include "wifi_config.h"

void ClimbtricsWiFi::begin(const char* name) {
  name_ = name;
  WiFi.setHostname(name);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);
  WiFi.begin(CLIMBTRICS_WIFI_SSID, CLIMBTRICS_WIFI_PASSWORD);
}

void ClimbtricsWiFi::closeClient() {
  client_.stop();
  streaming_ = false;
}

void ClimbtricsWiFi::end() {
  closeClient();
  if (listening_) server_.end();
  if (mdns_) MDNS.end();
  listening_ = false;
  mdns_ = false;
  WiFi.mode(WIFI_OFF);
}

bool ClimbtricsWiFi::sendPacket(const uint8_t* data, size_t length) {
  // Never wait for a slow hub. Close on a partial write so the next connection
  // starts on a fresh frame boundary.
  if (lwip_send(client_.fd(), data, length, MSG_DONTWAIT) == static_cast<int>(length)) {
    return true;
  }
  closeClient();
  return false;
}

bool ClimbtricsWiFi::poll() {
  if (WiFi.status() != WL_CONNECTED) {
    if (listening_) {
      closeClient();
      server_.end();
      if (mdns_) MDNS.end();
      listening_ = false;
      mdns_ = false;
    }
    return false;
  }

  if (!listening_) {
    server_.begin();
    listening_ = static_cast<bool>(server_);
    if (!listening_) {
      server_.end();
      return false;
    }
    server_.setNoDelay(true);
    mdns_ = MDNS.begin(name_);
    Serial.printf("[WiFi] %s at %s:8765%s\n", name_, WiFi.localIP().toString().c_str(),
                  mdns_ ? " (mDNS ready)" : " (mDNS unavailable)");
  }

  if (client_.fd() < 0 || millis() - lastCommand_ >= (streaming_ ? 75000 : 10000)) {
    closeClient();
    client_ = server_.accept();
    if (client_.fd() < 0) return false;
    lastCommand_ = millis();

    char greeting[64];
    const int length = snprintf(greeting, sizeof(greeting), "CLMB-WIFI 1 %s\n", name_);
    if (length < 0 || static_cast<size_t>(length) >= sizeof(greeting) ||
        !sendPacket(reinterpret_cast<const uint8_t*>(greeting), length)) return false;
  }

  // Limit each poll so commands cannot starve the sensor queues.
  for (int i = 0; i < 8; ++i) {
    uint8_t command;
    const int bytes = lwip_recv(client_.fd(), &command, 1, MSG_DONTWAIT);
    if (bytes < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
    if (bytes != 1) {
      closeClient();
      return false;
    }
    const int64_t received = esp_timer_get_time();
    lastCommand_ = millis();
    if (command == 'S') {
      streaming_ = true;
    } else if (command == 'T') {
      // ESP32 is little-endian. Kind 3 is a clock reply with two uptime stamps.
      uint8_t reply[24] = {'C', 'L', 'M', 'B', 1, 3, 16, 0};
      memcpy(reply + 8, &received, sizeof(received));
      const int64_t sent = esp_timer_get_time();
      memcpy(reply + 16, &sent, sizeof(sent));
      if (!sendPacket(reply, sizeof(reply))) return false;
    } else {
      closeClient();
      return false;
    }
  }
  return streaming_;
}
