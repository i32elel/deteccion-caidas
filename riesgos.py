"""Riesgos laborales a partir del esqueleto y del equipo de protección.

Reglas sobre los 17 puntos COCO que ya da la pose:
  postura   -> tronco inclinado más de 60° de forma sostenida
  brazos    -> trabajo con las manos por encima de la cabeza de forma sostenida
  inmovil   -> persona tumbada y sin moverse
  zona      -> pies dentro de la zona restringida
  correr    -> desplazamiento rápido (más de 1,5 alturas de cuerpo por segundo)
  cuclillas -> agachado o de rodillas mucho tiempo
Y, con otros modelos, uso del móvil, carretilla cerca de una persona a pie, fuego y humo.
Y, con el modelo de protección (models/epi.pt), falta de equipo obligatorio.

Limitación: los ángulos se miden en la imagen (2D). La inclinación del tronco
solo es fiable si la cámara ve a la persona de lado.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from comun import N_KP

GRADOS_TRONCO = 60
SEG = {"postura": 4.0, "brazos": 5.0, "inmovil": 10.0, "zona": 0.5}
TEXTO = {
    "postura": "Tronco muy inclinado",
    "brazos": "Manos por encima de la cabeza",
    "inmovil": "Persona tumbada sin moverse",
    "zona": "Persona en zona restringida",
}
# equipo -> (clase que indica que falta, nombre, aviso)
EPI = {
    "casco": ("no_helmet", "Casco", "Persona sin casco"),
    "chaleco": ("no_vest", "Chaleco", "Persona sin chaleco"),
    "guantes": ("no_gloves", "Guantes", "Persona sin guantes"),
    "botas": ("no_boots", "Botas", "Persona sin botas de seguridad"),
    "gafas": ("no_goggle", "Gafas", "Persona sin gafas de protección"),
}
EXTRA = {"fuego": "Fuego y humo", "carretilla": "Carretillas", "movil": "Uso del móvil"}
SEG |= {"correr": 0.4, "cuclillas": 30.0, "movil": 4.0, "carretilla": 1.0}
TEXTO |= {"correr": "Persona corriendo", "cuclillas": "Mucho tiempo en cuclillas o de rodillas",
          "movil": "Persona usando el móvil", "carretilla": "Persona a pie cerca de una carretilla",
          "fuego": "Posible fuego", "humo": "Posible humo"}
SEG |= {k: 3.0 for k in EPI}
TEXTO |= {k: v[2] for k, v in EPI.items()}
CONF = 0.4
MOV_MAX = 0.06   # desplazamiento máximo (en alturas de imagen) para considerar "inmóvil"
GRACIA = 0.6     # s que una condición puede fallar sin reiniciar la cuenta
GRACIA_EPI = 1.6  # el modelo de protección solo se consulta dos veces por segundo


def equipo_que_falta(v, detecciones, exigido):
    """detecciones: [(clase, conf, cx, cy)] normalizadas -> equipo exigido que le falta a esta persona."""
    cx, cy, w, h = v[N_KP * 3: N_KP * 3 + 4]
    dentro = {c for c, _, x, y, *_ in detecciones if abs(x - cx) <= w * 0.55 and abs(y - cy) <= h * 0.55}
    return {k for k in exigido if EPI[k][0] in dentro}


def cerca_de_carretilla(v, detecciones):
    """Persona a pie junto a una carretilla. Quien va dentro (el conductor) no cuenta."""
    cx, cy, w, h = v[N_KP * 3: N_KP * 3 + 4]
    for c, _, x, y, a, b in detecciones:
        if c != "forklift" or (abs(cx - x) < a * 0.4 and abs(cy - y) < b * 0.4):
            continue
        hueco = abs(cx - x) - (w + a) / 2
        mismo_suelo = abs((cy + h / 2) - (y + b / 2)) < h * 0.35  # pies y ruedas a una profundidad parecida
        if hueco < h * 0.5 and mismo_suelo:
            return True
    return False


def con_movil(v, telefonos):
    """¿Hay un teléfono junto a una mano visible? telefonos: [(cx, cy)] normalizados."""
    xy, conf = v[: N_KP * 2].reshape(N_KP, 2), v[N_KP * 2: N_KP * 3]
    alto = v[N_KP * 3 + 3]
    return any(conf[m] >= CONF and np.hypot(*(xy[m] - t)) < alto * 0.18 for m in (9, 10) for t in telefonos)


def _medio(xy, conf, a, b):
    """Punto medio de un par; si solo se ve uno, ese; si ninguno, None."""
    vis = [i for i in (a, b) if conf[i] >= CONF]
    return xy[vis].mean(0) if vis else None


def medir(v, ancho, alto):
    """Vector de un frame (N_FEAT) -> medidas geométricas, corregidas por la proporción de la imagen."""
    xy = v[: N_KP * 2].reshape(N_KP, 2) * [ancho / alto, 1.0]
    conf = v[N_KP * 2: N_KP * 3]
    cx, cy, w, h = v[N_KP * 3: N_KP * 3 + 4]
    hombros, caderas = _medio(xy, conf, 5, 6), _medio(xy, conf, 11, 12)
    rodillas = _medio(xy, conf, 13, 14)
    angulo = muslo = None
    if hombros is not None and caderas is not None:
        dx, dy = hombros - caderas
        angulo = float(np.degrees(np.arctan2(abs(dx), -dy)))  # 0 = erguido, 90 = horizontal
    if caderas is not None and rodillas is not None:
        dx, dy = rodillas - caderas
        muslo = float(np.degrees(np.arctan2(abs(dx), dy)))    # 0 = vertical, 90 = horizontal
    tobillos = _medio(xy, conf, 15, 16)
    agachado = False
    if hombros is not None and caderas is not None and tobillos is not None and angulo <= GRADOS_TRONCO:
        agachado = (tobillos[1] - caderas[1]) < 0.6 * np.linalg.norm(hombros - caderas)
    cabeza = [xy[i, 1] for i in range(5) if conf[i] >= CONF]
    manos = [xy[i, 1] for i in (9, 10) if conf[i] >= CONF]
    return {
        "angulo": angulo,
        "tumbado": angulo is not None and angulo > 60 and (w * ancho) > (h * alto) * 1.1
                   and (muslo is None or muslo > 45),
        "manos_arriba": bool(cabeza and manos and min(manos) < min(cabeza)),
        "agachado": bool(agachado),
        "centro": np.array([cx * ancho / alto, cy]),
        "pies": (float(cx), float(cy + h / 2)),
    }


@dataclass
class Persona:
    desde: dict = field(default_factory=dict)
    ultima: dict = field(default_factory=dict)
    activos: set = field(default_factory=set)
    ancla: np.ndarray = None
    paso: deque = field(default_factory=lambda: deque(maxlen=12))


class VigilanteRiesgos:
    def __init__(self):
        self.personas = {}
        self.zona = None  # [x0, y0, x1, y1] normalizado

    def heredar(self, previo, tid):
        if previo in self.personas:
            self.personas[tid] = self.personas.pop(previo)

    def olvidar(self, tid):
        self.personas.pop(tid, None)

    def actualizar(self, tid, v, ancho, alto, ahora, faltan=(), vistos=()):
        """Devuelve (medidas, riesgos activos, riesgos que empiezan en este frame)."""
        p = self.personas.setdefault(tid, Persona())
        m = medir(v, ancho, alto)
        if p.ancla is None or np.linalg.norm(m["centro"] - p.ancla) > MOV_MAX:
            p.ancla = m["centro"]
            p.desde.pop("inmovil", None)
            p.activos.discard("inmovil")
        # velocidad horizontal en alturas de cuerpo por segundo; si la caja cambia de tamaño (persona
        # que entra o se corta) no se mide
        p.paso.append((ahora, m["centro"][0], v[N_KP * 3 + 3]))
        t0, x0, h0 = p.paso[0]
        dt, h1 = ahora - t0, v[N_KP * 3 + 3]
        rapido = (dt > 0.4 and 0.8 < h1 / max(h0, 1e-3) < 1.25 and m["angulo"] is not None and m["angulo"] < 45
                  and abs(m["centro"][0] - x0) / dt / max(h1, 1e-3) > 1.5)
        x, y = m["pies"]
        z = self.zona
        cond = {
            "postura": m["angulo"] is not None and m["angulo"] > GRADOS_TRONCO and not m["tumbado"],
            "brazos": m["manos_arriba"] and not m["tumbado"],
            "inmovil": m["tumbado"],
            "zona": z is not None and z[0] <= x <= z[2] and z[1] <= y <= z[3],
        }
        cond |= {"correr": rapido, "cuclillas": m["agachado"] and not m["tumbado"]}
        cond |= {k: k in vistos for k in ("movil", "carretilla")}
        cond |= {k: k in faltan for k in EPI}
        nuevos = []
        for k, si in cond.items():
            if si:
                p.desde.setdefault(k, ahora)
                p.ultima[k] = ahora
                if ahora - p.desde[k] >= SEG[k] and k not in p.activos:
                    p.activos.add(k)
                    nuevos.append(k)
            elif k in p.desde and ahora - p.ultima.get(k, 0) > (GRACIA if k in ("postura", "brazos", "inmovil", "zona", "correr") else GRACIA_EPI):
                p.desde.pop(k)
                p.activos.discard(k)
        return m, sorted(p.activos), nuevos
