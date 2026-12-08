#!/usr/bin/env python3
"""Keyboard control for JetBot using Adafruit_MotorHAT directly (curses).

W/S forward/back, A/D turn left/right, SPACE stop, +/- speed, Q quit.
Commands are latched: a key sets the command until the next key.
"""
import curses
import time

from Adafruit_MotorHAT import Adafruit_MotorHAT as HAT

LEFT_CHANNEL = 1    # same as gearagent.py
RIGHT_CHANNEL = 2
I2C_BUS = 1

SPEED = 150         # 0..255 (gearagent.py uses 150)
SPEED_STEP = 15
MIN_SPEED, MAX_SPEED = 60, 255
LOOP_DT = 0.05      # 20 Hz loop

# Inner wheel factor when turning: -1.0 = spin in place (as in gearagent.py),
# 0.0 = pivot on one wheel, 0.5 = gentle arc (may stall at low speed).
TURN_INNER = -1.0

# key -> (name, left factor, right factor), factors in -1..1
COMMANDS = {
    ord('w'): ('forward', 1.0, 1.0),
    ord('s'): ('backward', -1.0, -1.0),
    ord('a'): ('left', TURN_INNER, 1.0),
    ord('d'): ('right', 1.0, TURN_INNER),
    ord(' '): ('stop', 0.0, 0.0),
}


def drive(motor, factor, speed):
    """Set one motor from a -1..1 factor and a 0..255 base speed."""
    pwm = int(min(255, abs(factor) * speed))
    if pwm == 0:
        motor.run(HAT.RELEASE)
        return
    motor.setSpeed(pwm)
    motor.run(HAT.FORWARD if factor > 0 else HAT.BACKWARD)


def main(stdscr):
    driver = HAT(i2c_bus=I2C_BUS)
    left_motor = driver.getMotor(LEFT_CHANNEL)
    right_motor = driver.getMotor(RIGHT_CHANNEL)

    stdscr.nodelay(True)
    curses.curs_set(0)

    speed = SPEED
    name, left_f, right_f = COMMANDS[ord(' ')]

    try:
        while True:
            key = stdscr.getch()
            if key != -1:
                if 0 <= key < 256:
                    key = ord(chr(key).lower())
                if key == ord('q'):
                    break
                elif key in COMMANDS:
                    name, left_f, right_f = COMMANDS[key]
                elif key in (ord('+'), ord('=')):
                    speed = min(MAX_SPEED, speed + SPEED_STEP)
                elif key == ord('-'):
                    speed = max(MIN_SPEED, speed - SPEED_STEP)

            drive(left_motor, left_f, speed)
            drive(right_motor, right_f, speed)

            # (step 2 hook: save camera frame + command here)

            stdscr.erase()
            stdscr.addstr(0, 0, "W/S fwd/back  A/D left/right  SPACE stop  +/- speed  Q quit")
            stdscr.addstr(2, 0, "command: %-8s speed: %d" % (name, speed))
            stdscr.addstr(3, 0, "left: %+.2f  right: %+.2f" % (left_f, right_f))
            stdscr.refresh()

            time.sleep(LOOP_DT)
    finally:
        left_motor.run(HAT.RELEASE)
        right_motor.run(HAT.RELEASE)


if __name__ == '__main__':
    curses.wrapper(main)
