"""Piezas compartidas: pose, preprocesado infrarrojo, características y modelo."""
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
import torch
import torch.nn as nn

RAIZ = Path(__file__).resolve().parent
DIR_CLIPS = RAIZ / "data" / "clips"
DIR_VIDEOS = RAIZ / "data" / "videos"
DIR_MODELOS = RAIZ / "models"
DIR_LOGS = RAIZ / "logs"

FPS = 15          # todas las secuencias se llevan a 15 fps
VENTANA = 30      # 2 s de movimiento por decisión
N_KP = 17         # keypoints COCO
N_FEAT = N_KP * 3 + 5  # (x, y, conf) * 17 + bbox(cx, cy, w, h) + aspecto
POSE_MODELOS = ["yolo26n-pose.pt", "yolo11n-pose.pt"]

# Pares izquierda/derecha COCO para el volteo horizontal
PARES_LR = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def cargar_pose():
    from ultralytics import YOLO
    for nombre in POSE_MODELOS:
        try:
            return YOLO(nombre)
        except Exception as e:  # modelo no disponible en esta versión
            print(f"[pose] no se pudo cargar {nombre}: {e}")
    raise RuntimeError("No hay modelo de pose disponible")


_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def a_infrarrojo(frame):
    """Convierte cualquier imagen (RGB o IR) al mismo dominio: gris + CLAHE.

    Así el sistema funciona igual con una webcam normal, con una cámara IR
    de visión nocturna (850/940 nm) o con una térmica, y lo que se aprende
    con una sirve para las otras.
    """
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.dtype != np.uint8:  # térmicas de 16 bits
        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    frame = _clahe.apply(frame)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def personas_del_resultado(res):
    """Devuelve lista de (id, vector_frame[N_FEAT]) de un resultado de ultralytics."""
    out = []
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return out
    kxy = res.keypoints.xyn.cpu().numpy()
    kcf = res.keypoints.conf
    kcf = kcf.cpu().numpy() if kcf is not None else np.ones(kxy.shape[:2])
    boxes = res.boxes.xywhn.cpu().numpy()
    ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else list(range(len(boxes)))
    for i, tid in enumerate(ids):
        cx, cy, w, h = boxes[i]
        v = np.concatenate([kxy[i].reshape(-1), kcf[i], [cx, cy, w, h, w / max(h, 1e-3)]])
        out.append((tid, v.astype(np.float32)))
    return out


def normalizar_ventana(seq):
    """seq: (T, N_FEAT) -> características invariantes a posición y escala + velocidades."""
    seq = seq.copy()
    xy = seq[:, : N_KP * 2].reshape(len(seq), N_KP, 2)
    conf = seq[:, N_KP * 2 : N_KP * 3]
    box = seq[:, N_KP * 3 :]
    # referencia: centro de caderas y altura de la caja del primer frame
    ref = xy[0, 11:13].mean(0) if conf[0, 11:13].min() > 0.2 else box[0, :2]
    esc = max(box[0, 3], 0.05)
    xy = (xy - ref) / esc
    xy[conf < 0.2] = 0.0
    box_n = box.copy()
    box_n[:, 0:2] = (box[:, 0:2] - ref) / esc
    box_n[:, 2:4] = box[:, 2:4] / esc
    base = np.concatenate([xy.reshape(len(seq), -1), conf, box_n], axis=1)
    vel = np.diff(base, axis=0, prepend=base[:1])
    return np.concatenate([base, vel], axis=1).astype(np.float32)


class DetectorCaidas(nn.Module):
    def __init__(self, n_in=N_FEAT * 2, oculto=96):
        super().__init__()
        self.proy = nn.Sequential(nn.Linear(n_in, oculto), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(oculto, oculto, num_layers=2, batch_first=True, dropout=0.2, bidirectional=True)
        self.cabeza = nn.Sequential(nn.Linear(oculto * 2, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        h, _ = self.gru(self.proy(x))
        return self.cabeza(h.mean(1)).squeeze(-1)


def cargar_clasificador(ruta=None, device="cpu"):
    ruta = Path(ruta) if ruta else DIR_MODELOS / "best.pt"
    if not ruta.exists():
        return None
    m = DetectorCaidas()
    m.load_state_dict(torch.load(ruta, map_location=device, weights_only=True))
    return m.to(device).eval()


def guardar_clip(seq, etiqueta, origen):
    """Guarda una secuencia (T, N_FEAT) a 15 fps con etiqueta 1=caída, 0=normal."""
    DIR_CLIPS.mkdir(parents=True, exist_ok=True)
    nombre = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}_{origen}_{'caida' if etiqueta else 'normal'}.npz"
    ruta = DIR_CLIPS / nombre
    np.savez_compressed(ruta, seq=np.asarray(seq, np.float32), label=int(etiqueta), origen=origen)
    return ruta


class Limitador:
    """Deja pasar frames a FPS fijos, sea cual sea la cámara."""

    def __init__(self, fps=FPS):
        self.dt, self.t = 1.0 / fps, 0.0

    def __call__(self, ahora=None):
        ahora = time.monotonic() if ahora is None else ahora
        if ahora - self.t >= self.dt * 0.9:
            self.t = ahora
            return True
        return False
