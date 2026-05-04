import argparse
import base64
from io import BytesIO

import numpy as np
from PIL import Image
import cv2

import socketio
import eventlet
import eventlet.wsgi
from flask import Flask

import tensorflow as tf


# Must match preprocessing used during training
def preprocess_image(img_rgb: np.ndarray) -> np.ndarray:
    # img_rgb is RGB (from PIL)
    img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    img = img[60:135, :, :]                 # crop
    img = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Path to trained model (e.g., model.h5)")
    parser.add_argument("--throttle", type=float, default=0.20, help="Constant throttle value")
    parser.add_argument("--port", type=int, default=4567, help="Simulator port")
    args = parser.parse_args()

    # Load model
    model = tf.keras.models.load_model(args.model, compile=False)
    print(f"[OK] Loaded model: {args.model}")

    sio = socketio.Server()
    app = Flask(__name__)

    @sio.on("connect")
    def connect(sid, environ):
        print("Simulator connected:", sid)
        send_control(0.0, 0.0)

    @sio.on("telemetry")
    def telemetry(sid, data):
        if data is None:
            return

        # Image comes as base64 string
        img_b64 = data["image"]
        image = Image.open(BytesIO(base64.b64decode(img_b64)))
        img_rgb = np.asarray(image)

        # Preprocess + predict
        x = preprocess_image(img_rgb)
        x = np.expand_dims(x, axis=0)

        steering = float(model.predict(x, verbose=0)[0])
        throttle = float(args.throttle)

        send_control(steering, throttle)

    def send_control(steering, throttle):
        sio.emit(
            "steer",
            data={"steering_angle": str(steering), "throttle": str(throttle)},
            skip_sid=True,
        )

    app = socketio.Middleware(sio, app)
    print(f"[INFO] Listening on http://localhost:{args.port}")
    eventlet.wsgi.server(eventlet.listen(("", args.port)), app)


if __name__ == "__main__":
    main()
