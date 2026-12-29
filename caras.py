"""Identifica a cada persona por su cara y le da un ID estable. Todo en este ordenador.

  T1, T2… -> persona sin registrar. Solo vive en memoria: se borra al apagar la cámara.
  P1, P2… -> persona registrada con su consentimiento (data/caras/personas.json).

No se guardan fotos de la cara, sino 128 números que la describen. Siguen siendo datos
biométricos (RGPD, art. 9): registra solo a quien haya dado su permiso.
Modelos de OpenCV Zoo: YuNet (detecta la cara) y SFace (la compara).
"""
import json
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

from comun import DIR_MODELOS, N_KP, RAIZ

ARCHIVO = RAIZ / "data" / "caras" / "personas.json"
DETECTOR = DIR_MODELOS / "face_detection_yunet_2023mar.onnx"
COMPARADOR = DIR_MODELOS / "face_recognition_sface_2021dec.onnx"
IGUAL = 0.42      # parecido para decir "es la misma" (OpenCV recomienda 0,363; aquí más estricto)
DISTINTA = 0.30   # por debajo de esto con todos: es alguien nuevo. Entre ambos: no se decide
VOTOS = 3         # lecturas seguidas iguales antes de asignar o cambiar un ID
CARA_MIN = 45     # píxeles de ancho; más pequeña no es fiable
CADA = 0.4        # s entre lecturas
MAX_VEC = 12


def disponible():
    return DETECTOR.exists() and COMPARADOR.exists()


class Identificador:
    def __init__(self):
        self.lock = threading.RLock()
        self.registradas = self._leer()   # id -> {"nombre", "vec": [(128,)]}
        self.det = self.rec = None
        self.nueva_sesion()

    def nueva_sesion(self):
        with self.lock:
            self.sesion, self.n_t = {}, 0        # id temporal -> {"nombre": None, "vec": [...]}
            self.de_pista, self.votos, self.nuevas = {}, {}, {}
            self.t = 0.0

    # ---- disco
    def _leer(self):
        try:
            d = json.loads(ARCHIVO.read_text())
        except FileNotFoundError:
            return {}
        return {k: {"nombre": p["nombre"], "vec": [np.array(v, np.float32) for v in p["vec"]]} for k, p in d.items()}

    def _guardar(self):
        ARCHIVO.parent.mkdir(parents=True, exist_ok=True)
        tmp = ARCHIVO.with_suffix(".tmp")
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump({k: {"nombre": p["nombre"], "vec": [v.tolist() for v in p["vec"]]}
                       for k, p in self.registradas.items()}, f, ensure_ascii=False)
        os.replace(tmp, ARCHIVO)

    # ---- registro
    def registrar(self, tid, nombre):
        nombre = " ".join(str(nombre).split())[:40]
        if not nombre:
            raise ValueError("Escribe un nombre")
        with self.lock:
            if tid not in self.sesion:
                raise ValueError("Esa persona ya no está disponible. Que mire a la cámara y vuelve a probar.")
            usados = [int(k[1:]) for k in self.registradas]
            pid = f"P{max(usados, default=0) + 1}"
            p = self.sesion.pop(tid)
            self.registradas[pid] = {"nombre": nombre, "vec": p["vec"]}
            self.de_pista = {k: pid if v == tid else v for k, v in self.de_pista.items()}
            self.votos.clear()
            self._guardar()
            return pid

    def borrar(self, pid):
        with self.lock:
            if self.registradas.pop(pid, None) is None:
                raise ValueError("Esa persona no está registrada")
            self.de_pista = {k: v for k, v in self.de_pista.items() if v != pid}
            self.votos.clear()
            self._guardar()

    # ---- pistas del seguimiento
    def heredar(self, previo, tid):
        with self.lock:
            for d in (self.de_pista, self.votos, self.nuevas):
                if previo in d:
                    d[tid] = d.pop(previo)

    def olvidar(self, tid):
        with self.lock:
            for d in (self.de_pista, self.votos, self.nuevas):
                d.pop(tid, None)

    def quien(self, tid):
        return self.de_pista.get(tid)

    def lista(self):
        with self.lock:
            return ([{"id": k, "nombre": p["nombre"]} for k, p in self.registradas.items()]
                    + [{"id": k, "nombre": None} for k in self.sesion])

    # ---- lectura
    def _caras(self, frame):
        """[(cx, cy) en 0..1, vector normalizado] de cada cara con calidad suficiente."""
        if self.det is None:
            self.det = cv2.FaceDetectorYN.create(str(DETECTOR), "", (320, 320), 0.85)
            self.rec = cv2.FaceRecognizerSF.create(str(COMPARADOR), "")
        alto, ancho = frame.shape[:2]
        self.det.setInputSize((ancho, alto))
        _, caras = self.det.detect(frame)
        out = []
        for c in caras if caras is not None else []:
            if c[2] >= CARA_MIN:
                v = self.rec.feature(self.rec.alignCrop(frame, c)).flatten()
                out.append((((c[0] + c[2] / 2) / ancho, (c[1] + c[3] / 2) / alto), v / np.linalg.norm(v)))
        return out

    def _parecido(self, v):
        todos = {**self.registradas, **self.sesion}
        punt = {k: max(float(v @ w) for w in p["vec"]) for k, p in todos.items()}
        k = max(punt, key=punt.get, default=None)
        return k, punt.get(k, -1.0)

    def actualizar(self, frame, gente, ahora=None):
        ahora = time.time() if ahora is None else ahora
        if ahora - self.t < CADA or not gente:
            return
        self.t = ahora
        caras = self._caras(frame)
        with self.lock:
            for (x, y), v in caras:
                dentro = []
                for tid, f in gente:
                    cx, cy, w, h = f[N_KP * 3: N_KP * 3 + 4]
                    if abs(x - cx) <= w / 2 and abs(y - cy) <= h / 2:
                        dentro.append((w * h, tid))
                if len(dentro) == 1:  # dos cuerpos superpuestos: no se adivina de quién es la cara
                    self._votar(dentro[0][1], v)

    def _votar(self, tid, v):
        k, s = self._parecido(v)
        if s >= IGUAL:
            self.nuevas.pop(tid, None)
            vt = self.votos.setdefault(tid, deque(maxlen=VOTOS))
            vt.append(k)
            if len(vt) == VOTOS and len(set(vt)) == 1:
                self._asignar(tid, k)
            p = self.sesion.get(k)  # aprende otros ángulos, solo de quien no está registrado
            if p and self.de_pista.get(tid) == k and s < 0.75 and len(p["vec"]) < MAX_VEC:
                p["vec"].append(v)
        elif s < DISTINTA:
            self.votos.pop(tid, None)
            n = self.nuevas.setdefault(tid, [])
            if n and max(float(v @ w) for w in n) < IGUAL:
                n.clear()
            n.append(v)
            if len(n) >= VOTOS + 1:
                self.n_t += 1
                k = f"T{self.n_t}"
                self.sesion[k] = {"nombre": None, "vec": list(n)}
                self.nuevas.pop(tid)
                self._asignar(tid, k)

    def _asignar(self, tid, k):
        for otra in [t for t, x in self.de_pista.items() if x == k and t != tid]:
            del self.de_pista[otra]  # nadie está en dos sitios
        self.de_pista[tid] = k
