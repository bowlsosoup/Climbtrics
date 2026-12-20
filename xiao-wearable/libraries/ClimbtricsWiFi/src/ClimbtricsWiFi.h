#pragma once

#include <WiFi.h>

class ClimbtricsWiFi {
 public:
  void begin(const char* name);
  void end();
  bool poll();
  bool sendPacket(const uint8_t* data, size_t length);

 private:
  WiFiServer server_{8765};
  WiFiClient client_;
  const char* name_ = nullptr;
  bool listening_ = false;
  bool mdns_ = false;
  bool streaming_ = false;
  unsigned long lastCommand_ = 0;

  void closeClient();
};
