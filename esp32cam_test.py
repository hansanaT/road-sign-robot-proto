"""Live test of the trained model on the ESP32-CAM stream (or a webcam / image).

Usage:
    python3 esp32cam_test.py --source http://192.168.1.50:81/stream
    python3 esp32cam_test.py --source 0                  # laptop webcam fallback
    python3 esp32cam_test.py --image some_sign.png       # single image, top-3

Hold the sign inside the green square. Keys:
    q  quit
    s  save the current square crop to ./captures/ (collect these for fine-tuning)
"""
import argparse
import os
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np
import tensorflow as tf

from sign_preprocess import ACTION_CLASSES, CLASS_NAMES, preprocess


class LatestFrameReader(threading.Thread):
    """Reads the MJPEG stream in the background and keeps only the newest frame,
    so the classifier never lags behind on a backlog of old frames."""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.lock = threading.Lock()
        self.frame = None
        self.running = True

    def run(self):
        fails = 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                fails += 1
                if fails > 50:  # ~2.5 s of nothing: reconnect
                    print("stream lost, reconnecting ...")
                    self.cap.release()
                    self.cap = cv2.VideoCapture(self.source)
                    fails = 0
                time.sleep(0.05)
                continue
            fails = 0
            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        self.cap.release()


def classify(model, bgr):
    probs = model(preprocess(bgr)[None, ...], training=False).numpy()[0]
    return probs


def run_image(model, path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Could not read {path}")
    probs = classify(model, img)
    for cid in probs.argsort()[::-1][:3]:
        print(f"{probs[cid]:.3f}  [{cid:2d}] {CLASS_NAMES[cid]}")


def run_stream(model, source, crop_frac, threshold, window, votes):
    reader = LatestFrameReader(source)
    reader.start()
    history = deque(maxlen=window)
    os.makedirs("captures", exist_ok=True)
    print("waiting for frames ...")

    while True:
        frame = reader.read()
        if frame is None:
            if cv2.waitKey(50) & 0xFF == ord("q"):
                break
            continue

        h, w = frame.shape[:2]
        side = int(min(h, w) * crop_frac)
        x0, y0 = (w - side) // 2, (h - side) // 2
        roi = frame[y0:y0 + side, x0:x0 + side]

        probs = classify(model, roi)
        cid = int(probs.argmax())
        conf = float(probs[cid])
        history.append(cid if conf >= threshold else -1)

        # Only "accept" a sign if it won `votes` of the last `window` frames
        best, n = Counter(history).most_common(1)[0]
        accepted = best if (best != -1 and n >= votes) else None

        color = (0, 255, 0) if accepted is not None else (0, 200, 255)
        cv2.rectangle(frame, (x0, y0), (x0 + side, y0 + side), color, 2)
        cv2.putText(frame, f"raw: {CLASS_NAMES[cid]} {conf:.2f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if accepted is not None:
            action = ACTION_CLASSES.get(accepted, "(no action)")
            cv2.putText(frame, f"SIGN: {CLASS_NAMES[accepted]} -> {action}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Show what the network actually sees, enlarged, in the corner
        seen = cv2.cvtColor((preprocess(roi) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        seen = cv2.resize(seen, (96, 96), interpolation=cv2.INTER_NEAREST)
        frame[h - 96:h, w - 96:w] = seen

        cv2.imshow("ESP32-CAM sign test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            path = os.path.join("captures", f"{time.strftime('%Y%m%d_%H%M%S')}_{cid}.png")
            cv2.imwrite(path, roi)
            print("saved", path)

    reader.stop()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="output/trafficsignnet.keras")
    ap.add_argument("--source", help="ESP32-CAM stream URL, or a webcam index like 0")
    ap.add_argument("--image", help="classify a single image file instead")
    ap.add_argument("--crop", type=float, default=0.5,
                    help="centre square size as a fraction of the frame's short side")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--votes", type=int, default=5)
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.model)
    if args.image:
        run_image(model, args.image)
    elif args.source is not None:
        src = int(args.source) if args.source.isdigit() else args.source
        run_stream(model, src, args.crop, args.threshold, args.window, args.votes)
    else:
        ap.error("give --source or --image")


if __name__ == "__main__":
    main()