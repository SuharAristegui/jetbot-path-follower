#!/usr/bin/env python3
"""Keyboard control for JetBot (Adafruit_MotorHAT, curses) + dataset recording.

W/S forward/back, A/D turn left/right, SPACE stop, +/- speed,
R start/stop recording, Q quit.
Commands are latched: a key sets the command until the next key.

Dataset: data/session_<time>/images/000001.jpg ...
         data/session_<time>/commands.csv
"""
import csv
import curses
import os
import threading
import time

import cv2
from Adafruit_MotorHAT import Adafruit_MotorHAT as HAT

# ---------------- motors (unchanged from the working version) ----------------
LEFT_CHANNEL = 1
RIGHT_CHANNEL = 2
I2C_BUS = 1

SPEED = 150         # 0..255
SPEED_STEP = 15
MIN_SPEED, MAX_SPEED = 60, 255
LOOP_DT = 0.05      # 20 Hz loop

TURN_INNER = -1.0

COMMANDS = {
    ord('w'): ('forward', 1.0, 1.0),
    ord('s'): ('backward', -1.0, -1.0),
    ord('a'): ('left', TURN_INNER, 1.0),
    ord('d'): ('right', 1.0, TURN_INNER),
    ord(' '): ('stop', 0.0, 0.0),
}

# ---------------- camera / recording ----------------
SENSOR_W, SENSOR_H, CAM_FPS = 1280, 720, 30
CAM_W, CAM_H = 320, 180          # size of the saved images
CAMERA_PIPELINE = (
    "nvarguscamerasrc ! video/x-raw(memory:NVMM), width=%d, height=%d, "
    "format=NV12, framerate=%d/1 ! nvvidconv ! "
    "video/x-raw, width=%d, height=%d, format=BGRx ! videoconvert ! "
    "video/x-raw, format=BGR ! appsink drop=1 max-buffers=1"
) % (SENSOR_W, SENSOR_H, CAM_FPS, CAM_W, CAM_H)

REC_DT = 0.1                     # record at most 10 frames per second
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def drive(motor, factor, speed):
    """Set one motor from a -1..1 factor and a 0..255 base speed."""
    pwm = int(min(255, abs(factor) * speed))
    if pwm == 0:
        motor.run(HAT.RELEASE)
        return
    motor.setSpeed(pwm)
    motor.run(HAT.FORWARD if factor > 0 else HAT.BACKWARD)


class Camera:
    """Grabs frames in a background thread; latest() returns the newest one."""

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_PIPELINE, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open the camera (is another program using it?)")
        self.lock = threading.Lock()
        self.frame = None
        self.count = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop)
        self.thread.daemon = True
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
                    self.count += 1

    def latest(self):
        with self.lock:
            return self.frame, self.count

    def close(self):
        self.running = False
        self.thread.join(1.0)
        self.cap.release()


class Recorder:
    """Creates one session folder the first time recording starts."""

    def __init__(self, root):
        self.root = root
        self.session = None
        self.csv_file = None
        self.writer = None
        self.n = 0
        self.t0 = 0.0

    def _open(self):
        self.session = os.path.join(self.root, "session_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(os.path.join(self.session, "images"))
        self.csv_file = open(os.path.join(self.session, "commands.csv"), "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(["frame", "image", "t", "command", "left", "right", "speed"])
        self.t0 = time.time()

    def save(self, frame, command, left_f, right_f, speed):
        if self.session is None:
            self._open()
        self.n += 1
        rel = "images/%06d.jpg" % self.n
        cv2.imwrite(os.path.join(self.session, rel), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.writer.writerow([self.n, rel, "%.3f" % (time.time() - self.t0),
                              command, "%.2f" % left_f, "%.2f" % right_f, speed])
        self.csv_file.flush()

    def close(self):
        if self.csv_file is not None:
            self.csv_file.close()


def main(stdscr, camera, recorder):
    driver = HAT(i2c_bus=I2C_BUS)
    left_motor = driver.getMotor(LEFT_CHANNEL)
    right_motor = driver.getMotor(RIGHT_CHANNEL)

    stdscr.nodelay(True)
    curses.curs_set(0)

    speed = SPEED
    name, left_f, right_f = COMMANDS[ord(' ')]
    recording = False
    last_rec = 0.0
    last_count = -1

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
                elif key == ord('r'):
                    recording = not recording

            drive(left_motor, left_f, speed)
            drive(right_motor, right_f, speed)

            # ---- step 2: save the newest camera frame + the current command ----
            frame, count = camera.latest()
            now = time.time()
            if recording and frame is not None and count != last_count \
                    and now - last_rec >= REC_DT:
                recorder.save(frame, name, left_f, right_f, speed)
                last_rec, last_count = now, count

            stdscr.erase()
            stdscr.addstr(0, 0, "W/S fwd/back  A/D left/right  SPACE stop  +/- speed  R rec  Q quit")
            stdscr.addstr(2, 0, "command: %-8s speed: %d" % (name, speed))
            stdscr.addstr(3, 0, "left: %+.2f  right: %+.2f" % (left_f, right_f))
            stdscr.addstr(4, 0, "camera: %s" % ("ok" if frame is not None else "waiting..."))
            stdscr.addstr(5, 0, "recording: %s  frames saved: %d" %
                          ("ON " if recording else "off", recorder.n))
            if recorder.session:
                stdscr.addstr(6, 0, recorder.session)
            stdscr.refresh()

            time.sleep(LOOP_DT)
    finally:
        left_motor.run(HAT.RELEASE)
        right_motor.run(HAT.RELEASE)


if __name__ == '__main__':
    camera = Camera()
    recorder = Recorder(DATA_DIR)
    try:
        curses.wrapper(main, camera, recorder)
    finally:
        recorder.close()
        camera.close()
