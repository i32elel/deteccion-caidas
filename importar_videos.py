"""Convierte vídeos etiquetados en secuencias de pose para entrenar.

Pon los vídeos en:
  data/videos/caida/   -> vídeos cortos (2-10 s) donde alguien se cae
  data/videos/normal/  -> andar, sentarse, agacharse, tumbarse despacio...
Sirven vídeos RGB, de infrarrojo o térmicos. Solo se procesan los nuevos.
"""
import json
import sys

import cv2
import numpy as np

from comun import DIR_CLIPS, DIR_VIDEOS, FPS, a_infrarrojo, cargar_pose, personas_del_resultado, guardar_clip

EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".webm"}
REGISTRO = DIR_CLIPS / "_importados.json"


def secuencia_de_video(pose, ruta):
    cap = cv2.VideoCapture(str(ruta))
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30
    paso = max(fps_v / FPS, 1.0)
    siguiente, i, pistas = 0.0, 0, {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= siguiente:
            siguiente += paso
            res = pose.track(a_infrarrojo(frame), persist=True, verbose=False)[0]
            for tid, v in personas_del_resultado(res):
                pistas.setdefault(tid, []).append(v)
        i += 1
    cap.release()
    pose.predictor = None  # reinicia el tracker entre vídeos
    if not pistas:
        return None
    # la persona protagonista = la pista más larga
    return np.stack(max(pistas.values(), key=len))


def main():
    hechos = set(json.loads(REGISTRO.read_text())) if REGISTRO.exists() else set()
    nuevos = [(p, etq) for etq, sub in ((1, "caida"), (0, "normal"))
              for p in sorted((DIR_VIDEOS / sub).rglob("*")) if p.suffix.lower() in EXT and str(p) not in hechos]
    if not nuevos:
        print("[importar] no hay vídeos nuevos")
        return
    pose = cargar_pose()
    for ruta, etq in nuevos:
        seq = secuencia_de_video(pose, ruta)
        if seq is None or len(seq) < 10:
            print(f"[importar] sin persona útil: {ruta.name}")
        else:
            print(f"[importar] {ruta.name}: {len(seq)} frames -> {guardar_clip(seq, etq, 'video').name}")
        hechos.add(str(ruta))
        REGISTRO.write_text(json.dumps(sorted(hechos)))


if __name__ == "__main__":
    sys.exit(main())
