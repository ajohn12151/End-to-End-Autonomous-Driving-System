"""
sim_drive.py
Minimal inference server for Udacity self-driving car simulator.

Usage:
  1) Start Udacity simulator in AUTONOMOUS mode.
  2) Run:
       python sim_drive.py --model model.keras
"""

import argparse
import base64
from io import BytesIO

import numpy as np
from PIL import Image
import cv2

from flask import Flask
from flask_socketio import SocketIO, emit

from tensorflow import keras


app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")


def img_preprocess(img: np.ndarray) -> np.ndarray:
    # same preprocess as training
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img.astype(np.float32) / 255.0
    return img


class Driver:
    def __init__(self, model_path: str):
        self.model = keras.models.load_model(model_path)

    def predict(self, image_array: np.ndarray) -> float:
        x = np.expand_dims(image_array, axis=0)
        steering = float(self.model.predict(x, verbose=0)[0][0])
        return steering


driver: Driver | None = None


@socketio.on("connect")
def connect():
    print("Client connected")
    emit("manual", data={})


@socketio.on("telemetry")
def telemetry(data):
    if data is None:
        return

    # incoming camera image (base64)
    img_str = data["image"]
    image = Image.open(BytesIO(base64.b64decode(img_str)))
    image = np.asarray(image)

    preprocessed = img_preprocess(image)
    steering = driver.predict(preprocessed) if driver is not None else 0.0

    # Simple throttle rule (safer than constant)
    # Slow down a bit when turning hard.
    abs_turn = abs(steering)
    throttle = 0.20 if abs_turn < 0.10 else 0.14 if abs_turn < 0.20 else 0.10

    send_control(steering, throttle)


def send_control(steering: float, throttle: float):
    socketio.emit(
        "steer",
        data={"steering_angle": str(steering), "throttle": str(throttle)},
        skip_sid=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained model (.keras recommended)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4567)
    args = parser.parse_args()

    global driver
    driver = Driver(args.model)
    print(f"Loaded model from {args.model}")

    # NOTE: Udacity simulator connects to localhost:4567 by default.
    socketio.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
