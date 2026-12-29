"""Nota independiente: reproduce cada vídeo de data/prueba como si fuera la cámara.

Usa la misma regla que en vivo (suavizado, umbral y 3 fotogramas seguidos) y cuenta
por vídeo: ¿ha avisado o no? Guarda models/prueba.json, que muestra la web.
"""
import argparse
import json
import time

import numpy as np
import torch

from comun import DIR_MODELOS, RAIZ, VENTANA, cargar_clasificador, normalizar_ventana

DIR_PRUEBA = RAIZ / "data" / "prueba"


@torch.no_grad()
def curva(modelo, seq):
    # Hay vídeos de menos de 2 s, más cortos que la ventana. A TODOS (caídas y normales) se les
    # añaden 2 s con la persona quieta al principio, como si la cámara ya estuviera encendida.
    seq = np.concatenate([np.repeat(seq[:1], VENTANA, 0), seq])
    x = np.stack([normalizar_ventana(seq[i - VENTANA:i]) for i in range(VENTANA, len(seq) + 1)])
    ema, out = None, []
    for p in torch.sigmoid(modelo(torch.from_numpy(x))).tolist():
        ema = p if ema is None else 0.6 * ema + 0.4 * p
        out.append(ema)
    return out


def avisa(c, umbral):
    racha = 0
    for p in c:
        racha = racha + 1 if p >= umbral else 0
        if racha == 3:
            return True
    return False


def grupo(nombre):
    if nombre.startswith("cauca_") and "-s6_" in nombre:
        return "infrarrojo"  # la persona 6 de CAUCAFall está grabada con visión nocturna
    return {"urfd": "URFD", "cauca": "CAUCAFall", "gmdcsa": "GMDCSA-24"}.get(nombre.split("_")[0], "propios")


def evaluar(ruta=None, umbral=0.7, carpeta=DIR_PRUEBA):
    m = cargar_clasificador(ruta)
    cero = {"caidas": 0, "detectadas": 0, "normales": 0, "falsas": 0}
    r, grupos = cero | {"fallos": []}, {}
    for p in sorted(carpeta.glob("*.npz")):
        d = np.load(p)
        si, caida = avisa(curva(m, d["seq"]), umbral), int(d["label"]) == 1
        for d in (r, grupos.setdefault(grupo(p.stem), dict(cero))):
            d["caidas" if caida else "normales"] += 1
            d["detectadas" if caida else "falsas"] += si
        if si != caida:
            r["fallos"].append(p.stem)
    return r | {"umbral": umbral, "grupos": grupos}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo")
    ap.add_argument("--umbral", type=float, default=0.7)
    a = ap.parse_args()
    r = evaluar(a.modelo, a.umbral)
    print(json.dumps(r, indent=2))
    if a.modelo is None and a.umbral == 0.7:
        (DIR_MODELOS / "prueba.json").write_text(json.dumps(r | {"fecha": time.strftime("%Y-%m-%d %H:%M")}, indent=2))
