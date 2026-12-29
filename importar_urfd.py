"""Convierte UR Fall Detection (data/externos/urfd/*.mp4) en secuencias de esqueleto.

30 caídas + 40 actividades normales. Licencia CC BY-NC-SA 4.0 (uso académico). Citar:
  B. Kwolek, M. Kepski, "Human fall detection on embedded platform using depth maps and
  wireless accelerometer", Computer Methods and Programs in Biomedicine 117(3), 2014.

Reparto fijo por vídeo: 7 de cada 10 a data/clips (entrenar) y 3 de cada 10 a
data/prueba (NUNCA se usan para entrenar ni para elegir el modelo).
"""
import cv2
import numpy as np

from comun import DIR_CLIPS, RAIZ, a_infrarrojo, cargar_pose, personas_del_resultado

ORIGEN = RAIZ / "data" / "externos" / "urfd"
DIR_PRUEBA = RAIZ / "data" / "prueba"


def secuencia(pose, ruta):
    cap = cv2.VideoCapture(str(ruta))
    seq, i, leidos = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % 2 == 0:  # 30 -> 15 fps
            leidos += 1
            color = frame[:, frame.shape[1] // 2:]  # izquierda: profundidad; derecha: color
            color = cv2.resize(color, (640, 480))
            res = pose(a_infrarrojo(color), verbose=False)[0]
            gente = personas_del_resultado(res)
            if gente:  # solo hay una persona: la detección más segura
                seq.append(gente[int(res.boxes.conf.argmax())][1])
        i += 1
    cap.release()
    return seq, leidos


def main():
    DIR_CLIPS.mkdir(parents=True, exist_ok=True)
    DIR_PRUEBA.mkdir(parents=True, exist_ok=True)
    pose = cargar_pose()
    for ruta in sorted(ORIGEN.glob("*.mp4")):
        tipo, num = ruta.stem.split("-")[:2]
        etq = int(tipo == "fall")
        seq, leidos = secuencia(pose, ruta)
        destino = DIR_PRUEBA if int(num) % 10 in (3, 6, 9) else DIR_CLIPS
        estado = "ok" if len(seq) >= 12 else "DESCARTADO"
        if len(seq) >= 12:
            nombre = f"urfd_{tipo}-{num}_{'caida' if etq else 'normal'}.npz"
            np.savez_compressed(destino / nombre, seq=np.stack(seq), label=etq, origen="urfd")
        print(f"{ruta.stem}: persona en {len(seq)}/{leidos} -> {destino.name} {estado}")


if __name__ == "__main__":
    main()
