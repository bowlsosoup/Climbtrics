#ifndef CALIBRATION_H
#define CALIBRATION_H

// Define DEV_NAME in the main sketch BEFORE including this file, e.g.
//   #define DEV_NAME "climbtrics-imu-4"
// The matching calibration set is selected at compile time.
#ifndef DEV_NAME
#error "Define DEV_NAME before including calibration.h"
#endif

// Accel bias: m/s^2. Gyro bias: deg/s. Mag bias: uT.
struct CalibrationSet {
  const char* name;
  float accelBias[3];
  float accelScale[3];
  float gyroBias[3];     // measured reference; main sketch re-measures at boot
  float magBias[3];
  float magCorrection[3][3];
};

constexpr CalibrationSet CAL_TABLE[] = {
  // { "climbtrics-imu-1",
  //   {-0.054593f, -0.022475f, 0.144360f},
  //   {1.003109f, 1.003661f, 1.004845f},
  //   {0.295903f, 0.209818f, -0.709815f},
  //   {22.05f, 4.20f, 29.28f},
  //   {{0.866f, 0.004f, 0.089f},
  //    {0.004f, 0.893f, 0.136f},
  //    {0.089f, 0.136f, 1.322f}} },

  { "climbtrics-imu-1",
    {-0.054593f, -0.022475f, 0.144360f},
    {1.003109f, 1.003661f, 1.004845f},
    {0.295903f, 0.209818f, -0.709815f},
    {16.345f, -4.661f, 8.134f},
    {
    {0.87657f, 0.00863f, -0.01735f},
    {0.00863f, 0.85556f, 0.00434f},
    {-0.01735f, 0.00434f, 0.92251f},
  } },

  // { "climbtrics-imu-2",
  //   {0.052260f, 0.137838f, 0.026429f},
  //   {1.010572f, 1.003247f, 1.002392f},
  //   {0.415537f, -0.095484f, 0.271053f},
  //   {-8.31f, 5.58f, -4.71f},
  //   {{ 1.034f, -0.009f, -0.023f},
  //    {-0.009f,  0.969f,  0.003f},
  //    {-0.023f,  0.003f,  0.998f}} },

    { "climbtrics-imu-2",
    {0.052260f, 0.137838f, 0.026429f},
    {1.010572f, 1.003247f, 1.002392f},
    {0.415537f, -0.095484f, 0.271053f},
    {-4.652f, 6.046f, -8.161f},
    {
      {0.98855f, 0.02403f, -0.01141f},
      {0.02403f, 0.94737f, -0.00617f},
      {-0.01141f, -0.00617f, 0.96471f},
    }
    },

  // { "climbtrics-imu-3",
  //   {-0.092115f, 0.134573f, -0.086334f},
  //   {0.999469f, 0.988487f, 0.997987f},
  //   {-0.171770f, -0.468533f, -0.230052f},
  //   {8.37f, 4.69f, 21.83f},
  //   {{0.960f,  0.006f,  0.038f},
  //    {0.006f,  0.914f, -0.087f},
  //    {0.038f, -0.087f,  1.149f}} },

    { "climbtrics-imu-3",
    {-0.092115f, 0.134573f, -0.086334f},
    {0.999469f, 0.988487f, 0.997987f},
    {-0.171770f, -0.468533f, -0.230052f},
    {-4.652f, 6.046f, -8.161f},
    {
      {0.98855f, 0.02403f, -0.01141f},
      {0.02403f, 0.94737f, -0.00617f},
      {-0.01141f, -0.00617f, 0.96471f},
    } },

  // { "climbtrics-imu-4",
  //   {0.019801f, 0.167564f, 0.083567f},
  //   {0.999487f, 1.002697f, 0.998032f},
  //   {0.337721f, 0.117644f, 0.186222f},
  //   {-12.90f, 16.01f, 6.25f},
  //   {{0.986f,  0.009f,  0.037f},
  //    {0.009f,  0.981f, -0.007f},
  //    {0.037f, -0.007f,  1.036f}} },

  { "climbtrics-imu-4",
    {0.019801f, 0.167564f, 0.083567f},
    {0.999487f, 1.002697f, 0.998032f},
    {0.337721f, 0.117644f, 0.186222f},
    {-18.554f, 5.577f, 5.098f},
    {
    {0.83989f, -0.00288f, -0.00413f},
    {-0.00288f, 0.86372f, 0.00880f},
    {-0.00413f, 0.00880f, 0.86578f},
  }},
  
  // { "climbtrics-imu-5",
  //   {0.097215f, -0.023246f, 0.219980f},
  //   {0.995922f, 1.000405f, 0.995658f},
  //   {0.094011f, -0.077722f, -0.551943f},
  //   {-2.81f, -3.84f, 46.12f},
  //   {{0.545f, 0.014f, 0.002f},
  //    {0.014f, 0.518f, 0.134f},
  //    {0.002f, 0.134f, 3.579f}} },

  { "climbtrics-imu-5",
    {0.097215f, -0.023246f, 0.219980f},
    {0.995922f, 1.000405f, 0.995658f},
    {0.094011f, -0.077722f, -0.551943f},
    {-5.141f, -0.775f, -12.212f},
    {
    {0.77239f, 0.01522f, -0.03007f},
    {0.01522f, 0.90991f, -0.00615f},
    {-0.03007f, -0.00615f, 0.90805f},
  } },

};



constexpr int CAL_COUNT = sizeof(CAL_TABLE) / sizeof(CAL_TABLE[0]);

// Compile-time string compare and lookup (C++11 compatible: single return, recursion).
constexpr bool calStrEq(const char* a, const char* b) {
  return *a == *b && (*a == '\0' || calStrEq(a + 1, b + 1));
}
constexpr int calFind(const char* name, int i = 0) {
  return i >= CAL_COUNT ? -1 : (calStrEq(name, CAL_TABLE[i].name) ? i : calFind(name, i + 1));
}

constexpr int CAL_INDEX = calFind(DEV_NAME);
static_assert(CAL_INDEX >= 0, "DEV_NAME has no entry in calibration.h CAL_TABLE");

constexpr const CalibrationSet& CAL = CAL_TABLE[CAL_INDEX];

// Same names the main sketch already uses.
constexpr const float (&ACCEL_BIAS)[3]  = CAL.accelBias;
constexpr const float (&ACCEL_SCALE)[3] = CAL.accelScale;
constexpr const float (&GYRO_BIAS_DPS)[3] = CAL.gyroBias;
constexpr const float (&MAG_BIAS_UT)[3] = CAL.magBias;
constexpr const float (&MAG_CORRECTION)[3][3] = CAL.magCorrection;

#endif  // CALIBRATION_H