"""Genera web/demo.json: una caída animada en 3D y lo que responde el modelo REAL a ella.

La página la reproduce al hacer scroll. Vuelve a ejecutarlo tras entrenar
si quieres que la curva refleje el modelo nuevo:  .venv/bin/python generar_demo.py
"""
import json
import numpy as np
import torch

from comun import FPS, N_KP, RAIZ, VENTANA, cargar_clasificador, normalizar_ventana

F = np.array([0.86, 0, 0.51])   # hacia dónde mira la persona
L = np.array([-0.51, 0, 0.86])  # lateral
UP = np.array([0, 1.0, 0])
# ángulos en grados desde "arriba" hacia delante (180 = hacia abajo)
# tronco, cabeza, muslo i/d, tibia i/d, brazo i/d, antebrazo i/d, x de la pelvis
POSES = [
    (0.0, [3, 4, 160, 200, 178, 222, 204, 158, 176, 128, -1.05]),
    (0.6, [4, 5, 180, 178, 184, 212, 182, 178, 160, 150, -0.72]),
    (1.2, [3, 4, 200, 160, 222, 178, 158, 204, 128, 176, -0.40]),
    (1.8, [4, 5, 178, 180, 212, 184, 178, 182, 150, 160, -0.12]),
    (2.4, [5, 6, 162, 198, 180, 226, 200, 160, 172, 130, 0.12]),
    (2.75, [24, 10, 168, 212, 200, 262, 120, 96, 92, 70, 0.28]),
    (3.1, [46, 26, 176, 196, 262, 268, 104, 84, 84, 66, 0.42]),
    (3.45, [80, 62, 238, 246, 268, 270, 78, 66, 88, 60, 0.50]),
    (3.7, [90, 84, 268, 262, 270, 274, 92, 84, 98, 90, 0.52]),
    (6.0, [90, 88, 268, 258, 271, 276, 96, 90, 102, 98, 0.52]),
]
N = int(6.0 * FPS)


def d(ang, lat=0.0):
    a = np.radians(ang)
    v = np.sin(a) * F + np.cos(a) * UP + lat * L
    return v / np.linalg.norm(v)


def esqueleto(p):
    tr, ca, ml, mr, tl, tr2, bl, br, al, ar, x = p
    pel = np.array([x * 1.0, 0.0, 0.0])
    cu = pel + d(tr) * 0.50
    cab = cu + d(ca) * 0.20
    j = [pel, cu, cab]
    hom = [cu - d(tr) * 0.05 + s * L * 0.19 for s in (1, -1)]
    cod = [h + d(a, s * 0.16) * 0.29 for h, a, s in zip(hom, (bl, br), (1, -1))]
    mun = [c + d(a, s * 0.05) * 0.26 for c, a, s in zip(cod, (al, ar), (1, -1))]
    cad = [pel + s * L * 0.10 for s in (1, -1)]
    rod = [c + d(a, s * 0.03) * 0.43 for c, a, s in zip(cad, (ml, mr), (1, -1))]
    tob = [r + d(a) * 0.42 for r, a in zip(rod, (tl, tr2))]
    pie = [t + d(a - 82) * 0.17 for t, a in zip(tob, (tl, tr2))]
    j += hom + cod + mun + cad + rod + tob + pie
    j = np.array(j)
    radio = np.array([.12, .08, .11, .08, .08, .05, .05, .04, .04, .11, .11, .06, .06, .05, .05, .04, .04])
    j[:, 1] -= (j[:, 1] - radio).min()          # el punto más bajo toca el suelo
    j[:, 1] = np.maximum(j[:, 1], radio * 0.9)
    return j


def a_coco(j):
    """17 puntos COCO vistos por una cámara frontal de 4:3 (normalizados)."""
    cab, haz = j[2], F
    cara = [cab + haz * .10, cab + haz * .08 + L * .03 + UP * .03, cab + haz * .08 - L * .03 + UP * .03,
            cab + L * .08, cab - L * .08]
    p = np.array(cara + [j[i] for i in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)])
    xy = np.stack([0.5 + p[:, 0] / 4.0, 0.85 - p[:, 1] / 3.0], 1)
    a, b = xy.min(0), xy.max(0)
    w, h = (b - a) * 1.12
    c = (a + b) / 2
    return np.concatenate([xy.reshape(-1), np.full(N_KP, .95), [c[0], c[1], w, h, w / h]]).astype(np.float32)


t_k = np.array([t for t, _ in POSES])
val = np.array([v for _, v in POSES], float)
frames = []
for i in range(N):
    t = i / FPS
    k = min(np.searchsorted(t_k, t, "right") - 1, len(t_k) - 2)
    u = (t - t_k[k]) / (t_k[k + 1] - t_k[k])
    u = min(u, 1.0) if k in (4, 5, 6, 7) else 0.5 - 0.5 * np.cos(np.pi * min(u, 1.0))
    frames.append(esqueleto(val[k] * (1 - u) + val[k + 1] * u))

seq = np.stack([a_coco(j) for j in frames])
clf = cargar_clasificador()
probs = [None] * (VENTANA - 1)
with torch.no_grad():
    for i in range(VENTANA, N + 1):
        probs.append(round(float(torch.sigmoid(clf(torch.from_numpy(normalizar_ventana(seq[i - VENTANA:i]))[None]))), 4))
# mismo suavizado y misma regla que el detector en vivo: 3 frames seguidos sobre el umbral
UMBRAL, suave, racha, alarma, ema = 0.7, [], 0, None, None
for i, p in enumerate(probs):
    if p is not None:
        ema = p if ema is None else 0.6 * ema + 0.4 * p
        racha = racha + 1 if ema >= UMBRAL else 0
        if racha == 3 and alarma is None:
            alarma = i
    suave.append(None if ema is None else round(ema, 4))
(RAIZ / "web" / "demo.json").write_text(json.dumps(
    {"fps": FPS, "ventana": VENTANA, "umbral": UMBRAL, "impacto": round(3.45 * FPS), "alarma": alarma,
     "frames": [np.round(j, 3).tolist() for j in frames], "prob": suave}))
print("máximo:", max(p for p in suave if p is not None), "| frame de la alarma:", alarma)
