#!/usr/bin/env python3
"""Autonomous driving for JetBot with the trained path-following model.

Needs only numpy + OpenCV (no TensorFlow). Files next to this script:
    pathfollower.npz   weights (exported from pathfollower.h5 by export_weights.py)
    pathfollower.json  settings written by train.py

The network looks at the current camera image + the last K commands it sent
itself, and chooses forward / left / right.

SPACE  start / pause (starts PAUSED, motors off)
+ / -  speed           Q  quit (motors released)

Run:    python3 drive.py 2>gst.log
Test without moving the motors:  python3 drive.py --dry 2>gst.log
"""
import argparse
import curses
import json
import os
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- model settings (from train.py) ----------------
with open(os.path.join(HERE, 'pathfollower.json')) as f:
    CFG = json.load(f)
ALL = CFG['all']
CLASSES = CFG['classes']
K = CFG['k']
IMG_W, IMG_H = CFG['img_w'], CFG['img_h']

# ---------------- motors: same as keyboard_record.py ----------------
LEFT_CHANNEL, RIGHT_CHANNEL, I2C_BUS = 1, 2, 1
SPEED = 150                 # 0..255, as used while recording
SPEED_STEP = 15
MIN_SPEED, MAX_SPEED = 60, 255
TURN_INNER = -1.0           # must match the value used while recording

FACTORS = {                 # command -> (left factor, right factor)
    'forward': (1.0, 1.0),
    'backward': (-1.0, -1.0),
    'left': (TURN_INNER, 1.0),
    'right': (1.0, TURN_INNER),
    'stop': (0.0, 0.0),
}

# ---------------- camera: same as keyboard_record.py ----------------
SENSOR_W, SENSOR_H, CAM_FPS = 1280, 720, 30
CAM_W, CAM_H = 320, 180
CAMERA_PIPELINE = (
    "nvarguscamerasrc ! video/x-raw(memory:NVMM), width=%d, height=%d, "
    "format=NV12, framerate=%d/1 ! nvvidconv ! "
    "video/x-raw, width=%d, height=%d, format=BGRx ! videoconvert ! "
    "video/x-raw, format=BGR ! appsink drop=1 max-buffers=1"
) % (SENSOR_W, SENSOR_H, CAM_FPS, CAM_W, CAM_H)

# The dataset was recorded at ~7.4 frames/s (mean 0.135 s between frames), so
# "previous command" meant "0.135 s ago". Decide at the same rate.
LOOP_PERIOD = 0.135


# ======================= neural network in numpy =======================
class Model:
    CONVS = ['conv2d', 'conv2d_1', 'conv2d_2', 'conv2d_3']

    def __init__(self, path):
        w = np.load(path)
        self.w = dict((k, w[k].astype(np.float32)) for k in w.files)

    @staticmethod
    def _conv_same(x, k, b, stride=2):
        """3x3 convolution, stride 2, TF/Keras 'same' padding, ReLU."""
        ih, iw, ic = x.shape
        kh, kw, _, oc = k.shape
        oh, ow = -(-ih // stride), -(-iw // stride)
        ph = max((oh - 1) * stride + kh - ih, 0)
        pw = max((ow - 1) * stride + kw - iw, 0)
        xp = np.pad(x, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)),
                    mode='constant')
        cols = np.empty((oh, ow, kh * kw * ic), np.float32)
        for dy in range(kh):
            for dx in range(kw):
                j = (dy * kw + dx) * ic
                cols[:, :, j:j + ic] = xp[dy:dy + stride * oh:stride,
                                          dx:dx + stride * ow:stride, :]
        y = cols.reshape(oh * ow, -1).dot(k.reshape(-1, oc)) + b
        return np.maximum(y, 0).reshape(oh, ow, oc)

    def predict(self, img, prev):
        """img: (H,W,3) float32 in 0..1, BGR.  prev: (K*len(ALL),) one-hot.
        Returns probabilities over CLASSES."""
        w = self.w
        x = img
        for n in self.CONVS:
            x = self._conv_same(x, w[n + '_kernel'], w[n + '_bias'])
        x = np.maximum(x.reshape(-1).dot(w['dense_kernel']) + w['dense_bias'], 0)
        p = np.maximum(prev.dot(w['dense_1_kernel']) + w['dense_1_bias'], 0)
        h = np.concatenate([x, p])
        h = np.maximum(h.dot(w['dense_2_kernel']) + w['dense_2_bias'], 0)
        z = h.dot(w['command_kernel']) + w['command_bias']
        e = np.exp(z - z.max())
        return e / e.sum()


def preprocess(frame):
    """Same as training: the frame went through JPEG (quality 90) on disk,
    then cv2.resize INTER_AREA to IMG_W x IMG_H, then / 255."""
    ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    small = cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def history_vector(history):
    prev = np.zeros((K, len(ALL)), np.float32)
    prev[np.arange(K), history] = 1.0
    return prev.reshape(-1)


# ======================= camera and motors =======================
class Camera:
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


class Motors:
    def __init__(self, dry):
        self.dry = dry
        if not dry:
            from Adafruit_MotorHAT import Adafruit_MotorHAT as HAT
            self.HAT = HAT
            driver = HAT(i2c_bus=I2C_BUS)
            self.left = driver.getMotor(LEFT_CHANNEL)
            self.right = driver.getMotor(RIGHT_CHANNEL)

    def _drive(self, motor, factor, speed):
        pwm = int(min(255, abs(factor) * speed))
        if pwm == 0:
            motor.run(self.HAT.RELEASE)
            return
        motor.setSpeed(pwm)
        motor.run(self.HAT.FORWARD if factor > 0 else self.HAT.BACKWARD)

    def command(self, name, speed):
        if self.dry:
            return
        left_f, right_f = FACTORS[name]
        self._drive(self.left, left_f, speed)
        self._drive(self.right, right_f, speed)

    def stop(self):
        if self.dry:
            return
        self.left.run(self.HAT.RELEASE)
        self.right.run(self.HAT.RELEASE)


# ======================= main loop =======================
def run(stdscr, camera, model, motors, speed, dry):
    stdscr.nodelay(True)
    curses.curs_set(0)

    fresh_history = [ALL.index('forward')] * K
    history = list(fresh_history)
    driving = False
    name, probs, infer_ms = 'stop', None, 0.0
    status = ''
    last_count = -1
    next_t = time.time()
    last_t, rate = None, 0.0

    while True:
        key = stdscr.getch()
        if key != -1:
            if 0 <= key < 256:
                key = ord(chr(key).lower())
            if key == ord('q'):
                break
            elif key == ord(' '):
                driving = not driving
                history = list(fresh_history)
                if not driving:
                    motors.stop()
                    name = 'stop'
            elif key in (ord('+'), ord('=')):
                speed = min(MAX_SPEED, speed + SPEED_STEP)
            elif key == ord('-'):
                speed = max(MIN_SPEED, speed - SPEED_STEP)

        now = time.time()
        frame, count = camera.latest()
        if frame is None:
            motors.stop()
            status = 'waiting for camera...'
        elif now >= next_t and count != last_count:
            last_count = count
            t0 = time.time()
            probs = model.predict(preprocess(frame), history_vector(history))
            infer_ms = (time.time() - t0) * 1000.0
            idx = int(np.argmax(probs))
            if driving:
                name = CLASSES[idx]
                history = history[1:] + [ALL.index(name)]
                motors.command(name, speed)
            else:
                motors.stop()
                name = 'stop'
            status = 'DRIVING' if driving else 'PAUSED (press SPACE)'
            if last_t is not None:
                rate = 1.0 / max(now - last_t, 1e-3)
            last_t = now
            next_t = max(next_t + LOOP_PERIOD, now)

            stdscr.erase()
            stdscr.addstr(0, 0, "SPACE start/pause  +/- speed  Q quit" + ("   [DRY RUN]" if dry else ""))
            stdscr.addstr(2, 0, "state:   %s" % status)
            stdscr.addstr(3, 0, "command: %-8s speed: %d" % (name, speed))
            stdscr.addstr(4, 0, "model:   " + "  ".join(
                "%s %.2f" % (c, p) for c, p in zip(CLASSES, probs)))
            stdscr.addstr(5, 0, "history: " + " ".join(ALL[i] for i in history))
            stdscr.addstr(6, 0, "inference %.0f ms, loop %.1f Hz" % (infer_ms, rate))
            stdscr.refresh()
        time.sleep(0.005)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry', action='store_true', help='do not move the motors')
    parser.add_argument('--speed', type=int, default=SPEED)
    args = parser.parse_args()

    model = Model(os.path.join(HERE, 'pathfollower.npz'))
    motors = Motors(args.dry)
    camera = Camera()
    try:
        curses.wrapper(run, camera, model, motors, args.speed, args.dry)
    finally:
        motors.stop()
        camera.close()


if __name__ == '__main__':
    main()
