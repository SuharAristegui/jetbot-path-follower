# JetBot Path Follower

A JetBot (NVIDIA Jetson Nano 4GB) that learns to follow a line through **imitation learning**. You drive it with the keyboard while it records camera frames and commands. A small CNN is trained on that data, and then the robot drives itself.

The model looks at the **current camera image** and the **last 4 commands** it sent, and chooses `forward`, `left` or `right`.

## Pipeline

| Step | Script | Runs on | What it does |
|------|--------|---------|--------------|
| 1 | `keyboard_drive.py` | JetBot | Drive the robot with the keyboard (no recording) |
| 2 | `keyboard_record.py` | JetBot | Drive and record camera frames + commands to `data/` |
| 3 | `train.py` | PC | Train the model, save `pathfollower.h5` + `pathfollower.json` |
| 3b | `export_weights.py` | PC | Convert the `.h5` model to `pathfollower.npz` (numpy only) |
| 4 | `drive.py` | JetBot | Drive on its own with the trained model |

The JetBot does not need TensorFlow: `drive.py` runs the network with plain **numpy**, using the weights exported to `pathfollower.npz`.

## Hardware

- NVIDIA JetBot with a Jetson Nano 4GB
- CSI camera (read with OpenCV + GStreamer, `nvarguscamerasrc`)
- Adafruit Motor HAT: left motor on channel 1, right motor on channel 2, I2C bus 1

## Requirements

**On the JetBot** (Python 3): `numpy`, `opencv` with GStreamer support (included in JetPack) and `Adafruit_MotorHAT`.

**On the PC for training:**

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-train.txt
```

## Usage

### 1. Keyboard control

```bash
python3 keyboard_drive.py
```

| Key | Action |
|-----|--------|
| `W` / `S` | Forward / backward |
| `A` / `D` | Turn left / right (spins in place) |
| `Space` | Stop |
| `+` / `-` | Speed up / down |
| `Q` | Quit |

Commands are latched: a key keeps the robot doing that action until you press another one.

### 2. Record a dataset

```bash
python3 keyboard_record.py
```

Same keys as above, plus `R` to start/stop recording. Each run creates a session folder:

```
data/session_YYYYMMDD_HHMMSS/
├── images/000001.jpg, 000002.jpg, ...   (320x180)
└── commands.csv                          (frame, image, t, command, left, right, speed)
```

Frames are saved at up to 10 per second. Drive several laps along the line, in both directions if possible.

### 3. Train the model

Copy the `data/` folder from the robot to your PC, then:

```bash
python train.py            # or: python train.py path/to/data
python export_weights.py   # pathfollower.h5 -> pathfollower.npz
```

Training details:

- Images resized to 128x72. Inputs are the image plus the previous 4 commands, one-hot encoded.
- CNN: 4 conv layers (stride 2), with the previous commands joined in through a dense layer.
- Chronological 80/20 train/validation split per session.
- Augmentation: horizontal flip (left/right swapped), brightness and colour changes. The previous commands are hidden in 30% of the samples so the model has to use the image.
- Class weights, early stopping, and the best model saved by validation loss.
- At the end it prints accuracy against two baselines ("always forward" and "repeat the previous command") and a confusion matrix.

Copy `pathfollower.npz` and `pathfollower.json` to the JetBot, next to `drive.py`.

### 4. Autonomous driving

```bash
python3 drive.py 2>gst.log          # drive
python3 drive.py --dry 2>gst.log    # test the model without moving the motors
```

| Key | Action |
|-----|--------|
| `Space` | Start / pause (starts paused) |
| `+` / `-` | Speed up / down |
| `Q` | Quit |

The screen shows the chosen command, the model's probabilities, the command history and the inference time. The control loop runs every 0.135 s, the same rate the dataset was recorded at.

## Repository contents

- Trained model files (`pathfollower.h5`, `pathfollower.npz`, `pathfollower.json`) are included, so `drive.py` works straight away.
- The recorded dataset (`data/`) is not included because of its size.

## Author

Suhar Aristegui, Artificial Intelligence degree, EHU/UPV (Faculty of Informatics, Donostia)
