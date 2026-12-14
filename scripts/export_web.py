"""
Build the static browser demo assets in web/ from model.keras + a Udacity-format driving log.

  python scripts/export_web.py --data path/to/udacity/data --start 2900 --count 300

Writes:
  web/model/weights.bin + web/model/manifest.json  (raw float32 weights, rebuilt in TF.js)
  web/frames/NNNN.jpg + web/frames.json            (center-camera frames, human + Python-predicted steering)
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from train import img_preprocess, load_driving_log, read_rgb  # noqa: E402

from tensorflow import keras  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
WEB = os.path.join(ROOT, "web")


def export_weights(model, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    layers, blobs = [], []
    for layer in model.layers:
        ws = layer.get_weights()
        if not ws:
            continue
        layers.append({"name": layer.name, "shapes": [list(w.shape) for w in ws]})
        blobs += [w.astype("<f4").ravel() for w in ws]
    np.concatenate(blobs).tofile(os.path.join(out_dir, "weights.bin"))
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({"layers": layers}, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default=os.path.join(ROOT, "model.keras"))
    p.add_argument("--start", type=int, default=2900)
    p.add_argument("--count", type=int, default=300)
    args = p.parse_args()

    model = keras.models.load_model(args.model, compile=False)
    export_weights(model, os.path.join(WEB, "model"))

    df, img_dir = load_driving_log(args.data)
    rows = df.iloc[args.start : args.start + args.count]

    frames_dir = os.path.join(WEB, "frames")
    shutil.rmtree(frames_dir, ignore_errors=True)
    os.makedirs(frames_dir)

    imgs, out = [], []
    for i, (_, r) in enumerate(rows.iterrows()):
        src = os.path.join(img_dir, os.path.basename(str(r["center"]).strip().replace("\\", "/")))
        name = f"{i:04d}.jpg"
        shutil.copyfile(src, os.path.join(frames_dir, name))
        imgs.append(img_preprocess(read_rgb(src)))
        out.append({"f": name, "human": round(float(r["steering"]), 4)})

    preds = model.predict(np.asarray(imgs), verbose=0).ravel()
    for o, pr in zip(out, preds):
        o["py"] = round(float(pr), 4)

    human = np.array([o["human"] for o in out])
    mae = float(np.mean(np.abs(preds - human)))
    with open(os.path.join(WEB, "frames.json"), "w") as f:
        json.dump({"source": "Udacity CarND sample driving data (track 1)", "mae": round(mae, 4), "frames": out}, f)

    # self-check: export is complete and predictions are sane steering values
    assert len(out) == args.count
    assert np.all(np.abs(preds) < 1.5), "predictions out of steering range"
    print(f"exported {len(out)} frames, MAE vs human on this clip: {mae:.4f}")


if __name__ == "__main__":
    main()
