// Adapted from Adafruit AHRS examples/calibrated_orientation.
// https://github.com/adafruit/Adafruit_AHRS/tree/master/examples/calibrated_orientation
// Original example based on Paul Stoffregen's NXPMotionSense with adjustments
// for Adafruit Unified Sensor. This variant uses only LSM6DSO32 accel + gyro.
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_AHRS.h>
#include <Adafruit_LSM6DSO32.h>

Adafruit_LSM6DSO32 imu;
Adafruit_Mahony filter;

constexpr uint32_t FILTER_UPDATE_RATE_HZ = 100;
constexpr uint32_t UPDATE_PERIOD_US = 1000000 / FILTER_UPDATE_RATE_HZ;
constexpr uint8_t PRINT_EVERY_N_UPDATES = 5; // 20 Hz viewer output.
// Set both to GPIO numbers to override the selected board's default I2C pins.
constexpr int I2C_SDA_PIN = 6; // XIAO ESP32-C3 D4
constexpr int I2C_SCL_PIN = 7; // XIAO ESP32-C3 D5
float gyroBias[3] = {}; // rad/s, measured while stationary at each startup.
uint32_t lastUpdateUs;

void halt(const char* message) {
  Serial.println(message);
  while (true) delay(100);
}

void setup() {
  pinMode(8, OUTPUT);
  digitalWrite(8, HIGH);
  Serial.begin(115200);
  // Allow USB serial to open, but do not require a connected host to start.
  const uint32_t start = millis();
  while (!Serial && millis() - start < 3000) delay(10);
  if (I2C_SDA_PIN >= 0 && I2C_SCL_PIN >= 0) {
    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  } else {
    Wire.begin();
  }
  Wire.setClock(100000); // Conservative bus speed for wiring diagnostics.
  Serial.println("I2C scan: SDA=GPIO6 (D4), SCL=GPIO7 (D5)");
  uint8_t found = 0;
  for (uint8_t address = 1; address < 127; ++address) {
    Wire.beginTransmission(address);
    if (Wire.endTransmission() != 0) continue;
    ++found;
    Serial.printf("I2C device at 0x%02X", address);
    Wire.beginTransmission(address);
    Wire.write(0x0F); // WHO_AM_I register for ST IMUs.
    if (Wire.endTransmission(false) == 0 && Wire.requestFrom(address, uint8_t(1)) == 1) {
      Serial.printf("; register 0x0F = 0x%02X", Wire.read());
    }
    Serial.println();
  }
  if (!found) Serial.println("No I2C devices responded. Check wiring and power.");
  // SA0 low selects 0x6A; SA0 high selects 0x6B. WHO_AM_I should be 0x6C.
  if (!imu.begin_I2C(0x6A, &Wire) && !imu.begin_I2C(0x6B, &Wire)) {
    halt("LSM6DSO32 not found: check power, SDA/SCL, and address.");
  }
  imu.setAccelRange(LSM6DSO32_ACCEL_RANGE_4_G);
  imu.setGyroRange(LSM6DS_GYRO_RANGE_500_DPS);
  imu.setAccelDataRate(LSM6DS_RATE_104_HZ);
  imu.setGyroDataRate(LSM6DS_RATE_104_HZ);

  Serial.println("Keep IMU still: gyro calibration starts in 2 seconds.");
  delay(2000);
  constexpr size_t CALIBRATION_SAMPLES = 200;
  for (size_t i = 0; i < CALIBRATION_SAMPLES; ++i) {
    sensors_event_t accel, gyro, temperature;
    if (!imu.getEvent(&accel, &gyro, &temperature)) halt("IMU read failed during calibration.");
    gyroBias[0] += gyro.gyro.x;
    gyroBias[1] += gyro.gyro.y;
    gyroBias[2] += gyro.gyro.z;
    delay(10);
  }
  for (float& bias : gyroBias) bias /= CALIBRATION_SAMPLES;
  filter.begin(FILTER_UPDATE_RATE_HZ);
  Serial.println("Calibration done. Streaming 6-DoF orientation at 115200 baud.");
  lastUpdateUs = micros();
}

void loop() {
  static uint8_t counter = 0;
  const uint32_t now = micros();
  if (now - lastUpdateUs < UPDATE_PERIOD_US) {
    delay(1);
    return;
  }
  sensors_event_t accel, gyro, temperature;
  if (!imu.getEvent(&accel, &gyro, &temperature)) halt("IMU read failed.");
  const uint32_t sampleTime = micros();
  const float dt = (sampleTime - lastUpdateUs) * 1.0e-6f;
  lastUpdateUs = sampleTime;
  // Adafruit gyro events are rad/s; Mahony expects degrees/s and dt in seconds.
  // Acceleration is normalized inside the filter, so m/s^2 is accepted.
  filter.updateIMU((gyro.gyro.x - gyroBias[0]) * SENSORS_RADS_TO_DPS,
                   (gyro.gyro.y - gyroBias[1]) * SENSORS_RADS_TO_DPS,
                   (gyro.gyro.z - gyroBias[2]) * SENSORS_RADS_TO_DPS,
                   accel.acceleration.x, accel.acceleration.y,
                   accel.acceleration.z, dt);
  if (++counter < PRINT_EVERY_N_UPDATES) return;
  counter = 0;

  // Match calibrated_orientation's Bunny viewer protocol exactly.
  Serial.print("Orientation: ");
  Serial.print(filter.getYaw());
  Serial.print(", ");
  Serial.print(filter.getPitch());
  Serial.print(", ");
  Serial.println(filter.getRoll());

  float qw, qx, qy, qz;
  filter.getQuaternion(&qw, &qx, &qy, &qz);
  Serial.print("Quaternion: ");
  Serial.print(qw, 4);
  Serial.print(", ");
  Serial.print(qx, 4);
  Serial.print(", ");
  Serial.print(qy, 4);
  Serial.print(", ");
  Serial.println(qz, 4);
}
