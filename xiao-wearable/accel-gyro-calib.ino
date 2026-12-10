#include <Arduino.h>
#include <Wire.h>

constexpr float GRAVITY_M_S2 = 9.80665f;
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

constexpr int SamplesPerPose = 200;

bool capture(const char* pose, float accelMean[3], float gyroMean[3]) {
  while (Serial.available()) Serial.read();
  Serial.printf("Point %s straight up. Send any character, then hold still.\r\n", pose);
  while (!Serial.available()) delay(10);
  delay(750);

  float accelSum[3] = {}, gyroSum[3] = {};
  for (int sample = 0; sample < SamplesPerPose; ++sample) {
    float accel[3], gyro[3];
    if (!readImu(accel, gyro)) {
      Serial.println("IMU read failed. Reset to retry.");
      return false;
    }
    for (int axis = 0; axis < 3; ++axis) {
      accelSum[axis] += accel[axis];
      gyroSum[axis] += gyro[axis];
    }
    delay(12);
  }
  for (int axis = 0; axis < 3; ++axis) {
    accelMean[axis] = accelSum[axis] / SamplesPerPose;
    gyroMean[axis] = gyroSum[axis] / SamplesPerPose;
  }
  Serial.printf("Mean accel: %.3f, %.3f, %.3f m/s^2\r\n",
                accelMean[0], accelMean[1], accelMean[2]);
  return true;
}

void setup() {
  Serial.begin(115200);
  pinMode(9, OUTPUT);  // Matches the wearable firmware after boot.
  digitalWrite(9, LOW);
  delay(1500);
  if (!Wire.begin(6, 7, 100000) || !beginImu()) {
    Serial.println("IMU initialization failed.");
    return;
  }

  const char* poses[] = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  float readings[6][3];
  float gyroBias[3] = {};
  for (int pose = 0; pose < 6; ++pose) {
    float gyro[3];
    if (!capture(poses[pose], readings[pose], gyro)) return;
    for (int axis = 0; axis < 3; ++axis) gyroBias[axis] += gyro[axis] / 6.0f;
  }

  float bias[3], scale[3];
  for (int axis = 0; axis < 3; ++axis) {
    const float positive = readings[2 * axis][axis];
    const float negative = readings[2 * axis + 1][axis];
    const float span = positive - negative;
    if (span < 1.6f * GRAVITY_M_S2 || span > 2.4f * GRAVITY_M_S2) {
      Serial.printf("Invalid %c span: %.3f m/s^2. Check pose signs and sensor sensitivity.\r\n",
                    'X' + axis, span);
      return;
    }
    bias[axis] = (positive + negative) * 0.5f;
    scale[axis] = 2.0f * GRAVITY_M_S2 / span;
  }

  Serial.printf("constexpr float ACCEL_BIAS[3] = {%.6ff, %.6ff, %.6ff};\r\n",
                bias[0], bias[1], bias[2]);
  Serial.printf("constexpr float ACCEL_SCALE[3] = {%.6ff, %.6ff, %.6ff};\r\n",
                scale[0], scale[1], scale[2]);
  Serial.printf("Measured gyroBias (deg/s): {%.6f, %.6f, %.6f}\r\n",
                gyroBias[0], gyroBias[1], gyroBias[2]);
}

void loop() { delay(1000); }
