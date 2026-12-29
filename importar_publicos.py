"""Convierte CAUCAFall y GMDCSA-24 en secuencias de esqueleto.

  CAUCAFall (CC BY 4.0): 10 personas, 50 caídas y 50 actividades. Eraso et al., 2022.
  GMDCSA-24 (MIT): 4 personas, 79 caídas y 81 actividades. Alam et al., 2024.

El reparto es por PERSONA: las de prueba no aparecen en ningún vídeo de entrenamiento.
  prueba -> CAUCAFall personas 3, 6 y 9; GMDCSA-24 persona 4 (data/prueba)
"""
import re

import cv2
import numpy as np

from comun import DIR_CLIPS, FPS, RAIZ, a_infrarrojo, cargar_pose, personas_del_resultado

EXT = RAIZ / "data" / "externos"
DIR_PRUEBA = RAIZ / "data" / "prueba"


def videos():
    """(ruta, nombre, etiqueta, ¿es de prueba?)"""
    for p in sorted((EXT / "caucafall").glob("*.avi")):
        accion, s = re.fullmatch(r"(\w+?)S(\d+)", p.stem).groups()
        yield p, f"cauca_{accion}-s{s}", int(accion.startswith("Fall")), int(s) in (3, 6, 9)
    for p in sorted((EXT / "gmdcsa24").rglob("*.mp4")):
        s = re.search(r"Subject\s*(\d+)", str(p)).group(1)
        yield p, f"gmdcsa_s{s}-{p.parent.name}-{p.stem}", int("fall" in p.parent.name.lower()), s == "4"


def secuencia(pose, ruta):
    cap = cv2.VideoCapture(str(ruta))
    paso, sig, i, leidos, seq = max((cap.get(cv2.CAP_PROP_FPS) or 30) / FPS, 1), 0.0, 0, 0, []
    while cap.grab():
        if i >= sig:
            sig += paso
            leidos += 1
            frame = cap.retrieve()[1]
            k = 640 / max(frame.shape[:2])
            res = pose(a_infrarrojo(cv2.resize(frame, None, fx=k, fy=k)), verbose=False)[0]
            gente = personas_del_resultado(res)
            if gente:
                seq.append(gente[int(res.boxes.conf.argmax())][1])
        i += 1
    cap.release()
    return seq, leidos


def main():
    pose = cargar_pose()
    for ruta, nombre, etq, prueba in videos():
        destino = (DIR_PRUEBA if prueba else DIR_CLIPS) / f"{nombre}_{'caida' if etq else 'normal'}.npz"
        if destino.exists():
            continue
        seq, leidos = secuencia(pose, ruta)
        if len(seq) >= 12:
            np.savez_compressed(destino, seq=np.stack(seq), label=etq, origen=nombre.split("_")[0])
        print(f"{nombre}: persona en {len(seq)}/{leidos} -> {destino.parent.name}", "" if len(seq) >= 12 else "DESCARTADO", flush=True)


if __name__ == "__main__":
    main()
