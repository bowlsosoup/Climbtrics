from rpi_hardware_pwm import HardwarePWM
import time

p = HardwarePWM(pwm_channel=0, hz=50, chip=0)   # your PWM_CHIP
p.start(1500 / 20000 * 100)
time.sleep(10)
p.stop()