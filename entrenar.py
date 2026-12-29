"""Entrenamiento diario del clasificador de caídas.

- Usa todos los clips de data/clips (cámara + vídeos importados + correcciones).
- Genera caídas sintéticas a partir de movimiento normal (útil al principio).
- Compara el modelo nuevo con el actual sobre la misma validación y solo
  lo sustituye si es igual o mejor (nunca empeora de un día para otro).
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from comun import (DIR_CLIPS, DIR_LOGS, DIR_MODELOS, N_KP, PARES_LR, VENTANA, DetectorCaidas,
                   cargar_clasificador, normalizar_ventana)

# ---------------------------------------------------------------- datos

def cargar_clips():
    clips = []
    for p in sorted(DIR_CLIPS.glob("*.npz")):
        d = np.load(p)
        clips.append({"nombre": p.name, "seq": d["seq"], "label": int(d["label"])})
    return clips


def es_validacion(nombre):
    return int(hashlib.md5(nombre.encode()).hexdigest(), 16) % 5 == 0  # 20 % fijo entre días


def rellenar(seq, n=VENTANA):
    if len(seq) >= n:
        return seq
    return np.concatenate([np.repeat(seq[:1], n - len(seq), 0), seq])


def frame_impacto(seq):
    """Frame de máxima bajada (cadera / centro de caja) = momento de la caída."""
    y = seq[:, N_KP * 3 + 1].copy()  # cy de la caja
    cad = seq[:, [23, 25]].mean(1)   # y de caderas (kp 11 y 12)
    ok = seq[:, [N_KP * 2 + 11, N_KP * 2 + 12]].min(1) > 0.3
    y[ok] = cad[ok]
    v = np.convolve(np.diff(y, prepend=y[0]), np.ones(3) / 3, mode="same")
    return int(np.argmax(v))


def ventanas_caida(seq, rng, n):
    seq = rellenar(seq)
    imp = frame_impacto(seq)
    out = []
    for _ in range(n):
        fin = np.clip(imp + rng.integers(2, 13), VENTANA, len(seq))
        out.append(seq[fin - VENTANA:fin])
    return out


def ventanas_normales(seq, rng, n):
    seq = rellenar(seq)
    ini = rng.integers(0, len(seq) - VENTANA + 1, size=n)
    return [seq[i:i + VENTANA] for i in ini]


def caja_desde_kp(xy, conf, caja_prev):
    vis = conf > 0.2
    if vis.sum() < 3:
        return caja_prev
    p = xy[vis]
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    w, h = (x1 - x0) * 1.15 + 1e-3, (y1 - y0) * 1.15 + 1e-3
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, w, h, w / h], np.float32)


def caida_sintetica(win, rng):
    """Hace caer el esqueleto: rota alrededor de los tobillos y se queda en el suelo."""
    win = win.copy()
    xy = win[:, :N_KP * 2].reshape(len(win), N_KP, 2)
    conf = win[:, N_KP * 2:N_KP * 3]
    k = rng.integers(4, 16)
    dur = rng.integers(4, 11)
    ang_max = np.deg2rad(rng.uniform(65, 95)) * rng.choice([-1, 1])
    pivote = xy[k, 15:17].mean(0) if conf[k, 15:17].min() > 0.2 else xy[k].max(0)
    for t in range(k, len(win)):
        a = ang_max * min(1.0, ((t - k) / dur) ** 2)  # acelera como la gravedad
        c, s = np.cos(a), np.sin(a)
        rel = xy[k] - pivote + (xy[t] - xy[k]) * 0.2  # casi sin movimiento propio
        xy[t] = pivote + rel @ np.array([[c, -s], [s, c]]).T
        win[t, N_KP * 3:] = caja_desde_kp(xy[t], conf[t], win[t, N_KP * 3:])
    win[:, :N_KP * 2] = xy.reshape(len(win), -1)
    return win


def aumentar(win, rng):
    win = win.copy()
    T = len(win)
    xy = win[:, :N_KP * 2].reshape(T, N_KP, 2)
    conf = win[:, N_KP * 2:N_KP * 3]
    caja = win[:, N_KP * 3:]
    if rng.random() < 0.5:  # espejo
        xy[..., 0] = 1 - xy[..., 0]
        caja[:, 0] = 1 - caja[:, 0]
        for a, b in PARES_LR:
            xy[:, [a, b]] = xy[:, [b, a]]
            conf[:, [a, b]] = conf[:, [b, a]]
    esc = rng.uniform(0.7, 1.3)
    desp = rng.uniform(-0.15, 0.15, 2)
    xy[:] = (xy - 0.5) * esc + 0.5 + desp
    caja[:, :2] = (caja[:, :2] - 0.5) * esc + 0.5 + desp
    caja[:, 2:4] *= esc
    xy += rng.normal(0, 0.004, xy.shape)
    if rng.random() < 0.3:  # oclusiones (muebles, mantas, IR con poco contraste)
        conf[:, rng.choice(N_KP, rng.integers(1, 6), replace=False)] = 0
    win[:, :N_KP * 2] = xy.reshape(T, -1)
    if rng.random() < 0.5:  # velocidad distinta
        f = rng.uniform(0.8, 1.25)
        idx = np.clip(np.round(np.arange(T) * f + (T - T * f) * rng.random()), 0, T - 1).astype(int)
        win = win[idx]
    return win


def construir(clips, rng, por_clip, sinteticas, aug):
    X, y = [], []
    for c in clips:
        if c["label"] == 1:
            ws = ventanas_caida(c["seq"], rng, por_clip * 2)
            X += ws
            y += [1] * len(ws)
            antes = c["seq"][: max(frame_impacto(rellenar(c["seq"])) - 5, 0)]
            if len(antes) >= VENTANA:  # lo de antes de caerse es movimiento normal
                ws = ventanas_normales(antes, rng, por_clip // 2 or 1)
                X += ws
                y += [0] * len(ws)
        else:
            ws = ventanas_normales(c["seq"], rng, por_clip)
            X += ws
            y += [0] * len(ws)
            if sinteticas:
                ws = [caida_sintetica(w, rng) for w in ventanas_normales(c["seq"], rng, max(1, por_clip // 2))]
                X += ws
                y += [1] * len(ws)
    if aug:
        X = [aumentar(w, rng) for w in X]
    X = np.stack([normalizar_ventana(w) for w in X])
    return torch.from_numpy(X), torch.tensor(y, dtype=torch.float32)


# ---------------------------------------------------------------- entrenamiento

@torch.no_grad()
def evaluar(modelo, X, y, device, umbral=0.5):
    modelo.eval()
    p = torch.cat([torch.sigmoid(modelo(X[i:i + 512].to(device))).cpu() for i in range(0, len(X), 512)])
    pred = (p >= umbral).float()
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"f1": 2 * prec * rec / max(prec + rec, 1e-9), "precision": prec, "recall": rec,
            "exactitud": float((pred == y).float().mean()),
            "perdida": float(nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--sin-sinteticas", action="store_true")
    args = ap.parse_args()

    DIR_MODELOS.mkdir(exist_ok=True)
    DIR_LOGS.mkdir(exist_ok=True)
    clips = cargar_clips()
    n_c = sum(c["label"] for c in clips)
    n_n = len(clips) - n_c
    print(f"[entrenar] clips: {n_c} caídas, {n_n} normales")
    if n_n < 3 or (n_c == 0 and args.sin_sinteticas):
        print("[entrenar] faltan datos: graba con capturar.py o añade vídeos. Hoy no se entrena.")
        return

    sint = not args.sin_sinteticas
    tr = [c for c in clips if not es_validacion(c["nombre"])]
    va = [c for c in clips if es_validacion(c["nombre"])]
    if not va or not tr:
        random.Random(0).shuffle(clips)
        corte = max(1, len(clips) // 5)
        va, tr = clips[:corte], clips[corte:]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xv, yv = construir(va, np.random.default_rng(123), 6, sint, aug=False)
    if yv.sum() == 0 or yv.sum() == len(yv):
        print("[entrenar] la validación no tiene las dos clases; se usa una parte del entrenamiento")
        Xv, yv = construir(tr, np.random.default_rng(123), 3, sint, aug=True)

    modelo = DetectorCaidas().to(device)
    opt = torch.optim.AdamW(modelo.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epocas)
    rng = np.random.default_rng(int(time.time()))
    mejor, mejor_estado = None, None
    for ep in range(args.epocas):
        X, y = construir(tr, rng, 16, sint, aug=True)
        pos_w = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)], device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        modelo.train()
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            loss = crit(modelo(X[b].to(device)), y[b].to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        m = evaluar(modelo, Xv, yv, device)
        # a igual F1 gana la de menor pérdida: si no, se quedaba la primera época que
        # llegaba a 1.0, con probabilidades demasiado bajas para superar el umbral en vivo
        clave = (round(m["f1"], 4), -m["perdida"])
        if mejor is None or clave > mejor:
            mejor, mejor_estado = clave, {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        if ep % 5 == 0 or ep == args.epocas - 1:
            print(f"  época {ep:3d}  pérdida {tot / len(X):.4f}  val F1 {m['f1']:.3f}  recall {m['recall']:.3f}")

    modelo.load_state_dict(mejor_estado)
    nuevo = evaluar(modelo, Xv, yv, device)
    fecha = time.strftime("%Y%m%d_%H%M")
    ruta_nueva = DIR_MODELOS / f"caidas_{fecha}.pt"
    torch.save(mejor_estado, ruta_nueva)

    actual = cargar_clasificador(device=device)
    viejo = evaluar(actual, Xv, yv, device) if actual is not None else None
    promovido = viejo is None or (round(nuevo["f1"], 4), -nuevo["perdida"]) >= (round(viejo["f1"], 4), -viejo["perdida"])
    if promovido:
        shutil.copy(ruta_nueva, DIR_MODELOS / "best.pt")
    (DIR_MODELOS / "ultimo_entrenamiento.json").write_text(json.dumps(
        {"fecha": fecha, "nuevo": nuevo, "anterior": viejo, "promovido": promovido,
         "clips_caida": n_c, "clips_normal": n_n}, indent=2))

    hist = DIR_LOGS / "historial.csv"
    nueva_fila = not hist.exists()
    with hist.open("a", newline="") as f:
        w = csv.writer(f)
        if nueva_fila:
            w.writerow(["fecha", "clips_caida", "clips_normal", "f1", "precision", "recall", "f1_anterior", "promovido"])
        w.writerow([fecha, n_c, n_n, f"{nuevo['f1']:.4f}", f"{nuevo['precision']:.4f}", f"{nuevo['recall']:.4f}",
                    f"{viejo['f1']:.4f}" if viejo else "", promovido])
    estado = "NUEVO MODELO EN USO" if promovido else "se mantiene el anterior (era mejor)"
    print(f"[entrenar] F1 nuevo {nuevo['f1']:.3f} | anterior {viejo['f1'] if viejo else '-'} -> {estado}")


if __name__ == "__main__":
    main()
