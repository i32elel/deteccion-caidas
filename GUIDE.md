# User guide (camera version)

This is a short English version of [LEEME.md](LEEME.md). Run all commands from the project folder. Code comments and the web interface are in Spanish.

## How it works

The camera image is converted to grey with improved contrast, so the same model works with normal and infrared cameras. YOLO26n-pose finds the skeleton of each person. The last 2 seconds of movement go to a small GRU network that answers *fall* or *normal*.

## Install

```
python3 -m venv .venv
.venv/bin/pip install ultralytics lap
```

## Use the web app

```
.venv/bin/python servidor.py
```

Open http://127.0.0.1:8765 and turn on the camera from the page. Stop the server with Ctrl + C.

## Use the detector in a window

```
.venv/bin/python detectar.py
.venv/bin/python detectar.py --umbral 0.8
.venv/bin/python detectar.py --camara 1
```

`--umbral` sets the alarm threshold: a higher value gives fewer false alarms, a lower value misses fewer falls. `--camara` accepts a camera number or a stream address.

| Key | Action |
|---|---|
| c | Confirm a fall and save the last 4 seconds as a fall |
| x | False alarm: save them as normal movement |
| n | Save the current movement of everyone as normal |
| q | Quit |

## Add data and train

Put short videos in `data/videos/caida/` (falls) and `data/videos/normal/` (normal movement), then run:

```
.venv/bin/python importar_videos.py
.venv/bin/python entrenar.py
.venv/bin/python evaluar_prueba.py
```

A new model replaces the current one only if it scores the same or better on the same validation data. `evaluar_prueba.py` checks the model on separate test videos that are never used for training.

## Privacy

Training data contains skeleton positions, not images. A photo is saved in `logs/` only when an alarm is raised. Face recognition is optional and stores biometric data on your computer, so register only people who have given their permission.
