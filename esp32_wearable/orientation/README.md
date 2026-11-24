# LSM6DSO32 six-axis orientation

Adapted from Adafruit AHRS's `calibrated_orientation` example:
https://github.com/adafruit/Adafruit_AHRS/tree/master/examples/calibrated_orientation

Uses the Adafruit LSM6DS library and Adafruit AHRS Mahony `updateIMU` filter.
CS is held high on XIAO D8/GPIO8 before I2C starts. The fitted part is
LSM6DSO32TR; its WHO_AM_I register should read 0x6C.

No magnetometer or stored magnetic calibration is required. Gyro bias is
estimated at startup; hold the sensor stationary through the roughly four-second
startup calibration. Reset to recalibrate if the board was moving.
This is gyro bias calibration only, not full accelerometer calibration.

## Upload and view

1. Open `orientation.ino` and select the attached ESP32 board.
2. Connect the sensor's GND to board GND, power it according to its breakout's
   specification, and connect I2C SDA/SCL. Use 3.3 V I2C logic.
   DOIT ESP32 DevKit V1 defaults: SDA GPIO21, SCL GPIO22.
   XIAO ESP32-C3 defaults: SDA D4/GPIO6, SCL D5/GPIO7.
   Override `I2C_SDA_PIN` and `I2C_SCL_PIN` in the sketch if wired differently.
3. Upload, holding the sensor still during startup calibration. The sketch tries
   I2C addresses 0x6A and 0x6B.
4. Close Serial Monitor/Plotter and any Python script using the port.
5. In Chrome open https://adafruit.github.io/Adafruit_WebSerial_3DModelViewer/
   and connect to the board at 115200 baud.

Adafruit's current browser Bunny uses Web Serial directly, rather than
WebSockets. The sketch preserves the original `Orientation: heading, pitch,
roll` and `Quaternion: w, x, y, z` messages. If using a different WebSocket-based
Bunny, its serial-to-WebSocket bridge must accept this same format.

Roll and pitch are corrected using gravity. Without a magnetometer, yaw is
relative and drifts; this cannot measure compass heading. Rapid linear
acceleration can also temporarily affect tilt estimation. This sketch contains
no BLE, EMG acquisition, or network server.
