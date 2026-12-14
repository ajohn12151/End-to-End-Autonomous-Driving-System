# End-to-End Autonomous Driving: Steering from Pixels

**Live demo:** https://steering-from-pixels.vercel.app · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ajohn12151/End-to-End-Autonomous-Driving-System/blob/main/notebooks/demo.ipynb)

![Replay of the model steering on a held-out clip](media/demo.gif)

A convolutional neural network that drives a car **end to end**: one front-camera frame goes in, one steering angle comes out. There are no lane detectors, no hand-written rules and no planner in between. The architecture follows NVIDIA's *PilotNet* ([Bojarski et al., 2016](https://arxiv.org/abs/1604.07316)). It is trained by **behavioral cloning** (imitating a human driver's recorded steering) and drives closed-loop in the Udacity self-driving-car simulator through a Socket.IO control server.

## Try it

| | What you get |
|---|---|
| **[Browser demo](https://steering-from-pixels.vercel.app)** | The trained model runs **in your browser** (TensorFlow.js, no server). It replays a held-out drive with the predicted path, live angle readouts and a model-vs-human chart. You can also upload your own road image. |
| **[Colab notebook](https://colab.research.google.com/github/ajohn12151/End-to-End-Autonomous-Driving-System/blob/main/notebooks/demo.ipynb)** | Load the model, evaluate it on the held-out clip, inspect frames, upload an image, or retrain from scratch, all on the free CPU runtime. |
| **Simulator (local)** | `python sim_drive.py --model model.keras` while the [Udacity simulator](https://github.com/udacity/self-driving-car-sim) runs in Autonomous mode. |

## How it works

```
camera frame 320x160 RGB
  -> crop rows 60-135 (drop sky + hood) -> RGB->YUV -> 3x3 Gaussian blur -> resize 200x66 -> /255
  -> Conv 24@5x5/2 -> Conv 36@5x5/2 -> Conv 48@5x5/2 -> Conv 64@3x3 -> Conv 64@3x3   (ELU)
  -> Flatten -> Dense 100 -> Dense 50 -> Dense 10 -> Dense 1                         (ELU)
  -> steering angle in [-1, 1]  (x 25 deg)
```

252,219 parameters, MSE loss, Adam (lr 1e-3).

**Training tricks (`train.py`)**
- **Steering-histogram balancing.** Driving logs are mostly straight-ahead frames, so each of 25 steering bins is capped at 400 samples. Without this the model learns to always go straight.
- **Three cameras, one label.** Left and right camera frames are added with a ±0.15 steering correction, which teaches recovery from drifting off-center.
- **Augmentation on the fly** (NumPy/OpenCV only): random pan, zoom, brightness, and horizontal flip (with the steering negated).
- **Generator-based batches**, so the dataset never has to fit in memory.

**Inference**: `sim_drive.py` is a Flask-SocketIO server. It receives telemetry frames from the simulator, preprocesses them identically, predicts steering, and sends back steering plus a speed-aware throttle (it slows down in hard turns).

**Browser port**: `scripts/export_web.py` dumps the Keras weights to a flat `float32` binary, and `web/app.js` rebuilds the same network with TensorFlow.js layers. The preprocessing (crop, YUV, blur with reflect-101 borders, half-pixel bilinear resize) is re-implemented with tensor ops. The page reports its own agreement with Keras live: 0.08° mean absolute difference over the 300 frames (worst 0.34°).

## Results

Evaluated on a **held-out** stretch of Udacity's sample lap (rows 6900–7359, a curvy section). These frames were removed from training; the browser demo replays 300 of them (rows 6980–7279).

| Model | MAE, demo clip | Correlation with human, demo clip | MAE, full held-out stretch |
|---|---|---|---|
| **This model** (`train.py`, 10 epochs) | **2.87°** | **0.63** | 2.56° |
| Always drive straight (baseline) | 3.26° | n/a | 2.38° |
| Previous checkpoint (trained on my own sim laps) | 3.47° | 0.29 | 3.33° |

**Reading these honestly.** The human in this log steered with a keyboard, so the target is a step signal: long runs of 0° broken by sharp taps. That makes "always straight" a hard baseline on MAE. The model outputs a smooth, anticipatory curve that tracks the turns (correlation 0.63) without copying the taps. Correlation and the replay are the better guide to whether it learned to steer. Training ran 10 epochs on CPU, about 30 s per epoch. A 30-epoch run collapsed to a constant output, so the 10-epoch checkpoint ships.

![Training curve](plots/loss.png)

## Repo layout

```
train.py               training pipeline (Keras 3 / TF 2.17+)
sim_drive.py           closed-loop driving server for the Udacity simulator
model.keras            trained model
web/                   static TensorFlow.js demo (deployed to Vercel)
scripts/export_web.py  builds web/model + web/frames from model.keras and a driving log
notebooks/demo.ipynb   Colab notebook
traffic_signs.py       side project: German traffic-sign classifier (43 classes, LeNet-style CNN)
finding-lanes/         side project: classical lane detection (Canny + Hough transform)
colab/                 learning notebooks (perceptron, DNN, CNN, MNIST) from building up to this
```

## Run locally

```bash
pip install -r requirements.txt
# train on any Udacity-format log (driving_log.csv + IMG/)
python train.py --data path/to/data --epochs 10 --save-path model.keras
# rebuild the browser demo assets
python scripts/export_web.py --data path/to/data --start 6980 --count 300
python -m http.server -d web 8000
```

The simulator transport needs the pinned `python-socketio 4.x / engineio 3.x` in `requirements.txt` (the 2017 simulator binary speaks engine.io v3).

## Data & credits

Demo frames and training data: Udacity's public CarND behavioral-cloning sample driving log (simulator track 1). Architecture: NVIDIA, *End to End Learning for Self-Driving Cars* (2016).

## Status and plan

Done means a recruiter can see the model working in under a minute, with no install:
- [x] Model loads and predicts with current Keras 3 / TF; legacy duplicates (`Drive.py`, `test.py`, `model.h5`) removed
- [x] Browser demo (TensorFlow.js, Vercel), with in-browser vs Keras parity checked
- [x] Colab notebook: evaluate, inspect, upload, retrain
- [x] Held-out evaluation with a stated baseline
- [ ] Closed-loop simulator video (needs the simulator run locally; the demo today is open-loop replay)
