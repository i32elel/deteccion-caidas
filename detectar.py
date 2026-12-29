"""Detección de caídas en vivo con la cámara del ordenador (o una IR).

Cada persona recibe un ID mientras está en imagen. Teclas:
  c  -> "sí, ha habido una caída"     (guarda los últimos segundos como CAÍDA)
  x  -> "falsa alarma"                (guarda como NORMAL)
  n  -> guardar movimiento normal de todos
  q  -> salir
Lo que guardes aquí se usa en el entrenamiento de cada noche.
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch

from comun import (DIR_LOGS, FPS, VENTANA, Limitador, a_infrarrojo, cargar_clasificador, cargar_pose,
                   guardar_clip, normalizar_ventana, personas_del_resultado)

BUFFER = VENTANA * 2  # 4 s de historia por persona


def heuristica(win):
    """Respaldo sin modelo entrenado: bajada rápida + cuerpo horizontal."""
    cy, asp = win[:, -4], win[:, -1]
    bajada = (cy[-5:].mean() - cy[:10].mean()) / max(win[0, -2], 0.05)
    return float(np.clip(bajada * 1.5, 0, 1) * (asp[-5:].mean() > 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camara", default="0", help="índice (0, 1) o URL rtsp://")
    ap.add_argument("--umbral", type=float, default=0.7)
    ap.add_argument("--auto-normal", type=int, default=120, help="cada N s guarda movimiento normal (0=no)")
    ap.add_argument("--sin-ventana", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose = cargar_pose()
    clf = cargar_clasificador(device=device)
    print("[detectar] clasificador:", "models/best.pt" if clf else "NO entrenado aún -> regla simple")
    cap = cv2.VideoCapture(int(args.camara) if args.camara.isdigit() else args.camara)
    if not cap.isOpened():
        raise SystemExit(f"No se puede abrir la cámara {args.camara}")

    hist, prob, racha, alarma_hasta = {}, {}, {}, {}
    lim, ult_auto, ult_visto = Limitador(), time.time(), {}
    DIR_LOGS.mkdir(exist_ok=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not lim():
            continue
        img = a_infrarrojo(frame)
        res = pose.track(img, persist=True, verbose=False, device=device)[0]
        ahora = time.time()
        for tid, v in personas_del_resultado(res):
            hist.setdefault(tid, deque(maxlen=BUFFER)).append(v)
            ult_visto[tid] = ahora
            h = hist[tid]
            if len(h) >= VENTANA:
                win = np.stack(list(h)[-VENTANA:])
                if clf is not None:
                    with torch.no_grad():
                        x = torch.from_numpy(normalizar_ventana(win))[None].to(device)
                        p = float(torch.sigmoid(clf(x)))
                else:
                    p = heuristica(win)
                prob[tid] = 0.6 * prob.get(tid, p) + 0.4 * p
                racha[tid] = racha.get(tid, 0) + 1 if prob[tid] >= args.umbral else 0
                if racha[tid] == 3:
                    alarma_hasta[tid] = ahora + 10
                    cv2.imwrite(str(DIR_LOGS / f"caida_{time.strftime('%Y%m%d_%H%M%S')}_id{tid}.jpg"), img)
                    print(f"\a[ALERTA] posible caída de la persona {tid} (p={prob[tid]:.2f})")
        for tid in [t for t, s in ult_visto.items() if ahora - s > 5]:  # personas que se fueron
            for d in (hist, prob, racha, ult_visto, alarma_hasta):
                d.pop(tid, None)

        if args.auto_normal and ahora - ult_auto > args.auto_normal and not alarma_hasta:
            for tid, h in hist.items():
                if len(h) == BUFFER and prob.get(tid, 0) < 0.2:
                    guardar_clip(np.stack(h), 0, "auto")
            ult_auto = ahora

        tecla = -1
        if not args.sin_ventana:
            vis = res.plot(boxes=False)
            for tid, v in personas_del_resultado(res):
                cx, cy, w, hh = v[-5:-1]
                H, W = vis.shape[:2]
                x0, y0 = int((cx - w / 2) * W), int((cy - hh / 2) * H)
                alarma = alarma_hasta.get(tid, 0) > ahora
                col = (0, 0, 255) if alarma else (0, 200, 0)
                cv2.rectangle(vis, (x0, y0), (int((cx + w / 2) * W), int((cy + hh / 2) * H)), col, 2)
                cv2.putText(vis, f"ID {tid}  caida {prob.get(tid, 0):.2f}", (x0, max(y0 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            if any(t > ahora for t in alarma_hasta.values()):
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 40), (0, 0, 255), -1)
                cv2.putText(vis, "CAIDA DETECTADA  (c=confirmar, x=falsa alarma)", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Deteccion de caidas", vis)
            tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord("q"):
            break
        if tecla in (ord("c"), ord("x")):
            # la persona con más probabilidad de caída es la que se etiqueta
            objetivo = max(prob, key=prob.get) if prob else None
            if objetivo is not None and len(hist[objetivo]) >= 10:
                r = guardar_clip(np.stack(hist[objetivo]), 1 if tecla == ord("c") else 0, "camara")
                print(f"[guardado] {r.name}")
                alarma_hasta.pop(objetivo, None)
        if tecla == ord("n"):
            for tid, h in hist.items():
                if len(h) >= VENTANA:
                    print(f"[guardado] {guardar_clip(np.stack(h), 0, 'camara').name}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
