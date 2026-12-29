# Fall Detection with a Camera and with a Motion Sensor

**Status: early stage, work in progress.** The goal is to detect falls in two different ways:

| Approach | How it works | Status |
|---|---|---|
| Camera | A computer analyses the movement of each person in the video | First working version, in this repository |
| Wearable | An ESP32 with an MPU6050 motion sensor, worn on the body | Just started, in [tfg-fall-detection-esp32](https://github.com/i32elel/tfg-fall-detection-esp32) |

## Camera version

A local web app that gives an alert when a person falls, using a normal or infrared camera. YOLO26n-pose extracts the skeleton of each person, and a small GRU neural network decides whether the last 2 seconds of movement are a fall. It also watches for risky postures, restricted areas and missing protective equipment.

### First results

On 21 test videos that were not used for training, it detected 8 of 9 falls and gave 3 false alarms in 12 normal videos. This is a small sample. It is not a certified medical or safety device.

### Run it

```
python3 -m venv .venv
.venv/bin/pip install ultralytics lap
.venv/bin/python servidor.py
```

Then open http://127.0.0.1:8765. The server only listens on your own computer, and the camera stays off until you turn it on.

User guide in English: [GUIDE.md](GUIDE.md). Longer version in Spanish: [LEEME.md](LEEME.md)

## What is not included

Videos, clips, logs and face data are not in the repository. Ultralytics downloads the base YOLO models on first use. The face models are optional: download `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` from OpenCV Zoo and put them in `models/`.

## Third-party data and software

| Resource | License or source |
|---|---|
| UR Fall Detection | CC BY-NC-SA 4.0, non-commercial use. Kwolek and Kepski, 2014 |
| CAUCAFall and GMDCSA-24 | Public fall datasets |
| Construction-PPE (Ultralytics) | CC BY 4.0 |
| Ultralytics YOLO | AGPL-3.0 |

## Author and license

Copyright (C) 2026 Khalid El Khiraoui

This project is released under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0). You may use, modify and share it, but shared or online versions must offer their source code under the same license.

Additional term under section 7(b) of the license: copies and modified versions must keep this notice and name Khalid El Khiraoui as the original author.

Third-party data, models and software keep their own licenses, listed above.
