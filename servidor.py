"""Web del proyecto: sirve la página y la conecta con el detector real.

  .venv/bin/python servidor.py            -> http://127.0.0.1:8765
  .venv/bin/python servidor.py --puerto 9000

Solo escucha en este ordenador: el vídeo de la cámara no sale a la red.
La cámara no se enciende hasta que se pulsa el botón en la página.
"""
import argparse
import csv
import json
import re
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import torch

import caras
from comun import (DIR_CLIPS, DIR_LOGS, DIR_MODELOS, FPS, N_KP, RAIZ, VENTANA, Limitador, a_infrarrojo,
                   cargar_clasificador, cargar_pose, guardar_clip, normalizar_ventana, personas_del_resultado)
from detectar import BUFFER, heuristica
from riesgos import (EPI, EXTRA, TEXTO, VigilanteRiesgos, cerca_de_carretilla, con_movil,
                     equipo_que_falta)

DIR_WEB = RAIZ / "web"
SERVICIO = "entrenar-caidas.service"
VISTAS = ("visible", "infrarrojo", "termico")
HUESOS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
TIPOS = {".html": "text/html; charset=utf-8", ".json": "application/json", ".js": "text/javascript",
         ".css": "text/css", ".woff2": "font/woff2", ".svg": "image/svg+xml", ".jpg": "image/jpeg"}


def ocultar_clave(fuente):
    return re.sub(r"//[^/@]*@", "//***@", str(fuente))


def torso_visible(win):
    """¿Se ve al menos un hombro y una cadera en la mitad de la ventana?
    Sin esto, una cabeza asomando por el borde puede parecer una caída."""
    c = win[:, N_KP * 2: N_KP * 3]
    return bool(((c[:, 5:7].max(1) > 0.3) & (c[:, 11:13].max(1) > 0.3)).mean() >= 0.5)


RUTAS = {"epi": DIR_MODELOS / "epi.pt", "fuego": DIR_MODELOS / "fuego.pt", "objetos": RAIZ / "yolo26n.pt"}
ESCENA = {"fire": "fuego", "smoke": "humo"}


class Motor:
    """Hilo de cámara + IA. Mismo proceso que detectar.py, con salida para la web."""

    def __init__(self):
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.pose = self.clf = None
        self.mtime_clf = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.hilo, self.parar_ev = None, threading.Event()
        self.umbral, self.vista = 0.7, "visible"
        self.modelos, self.exigido = {}, []        # nombre -> (modelo, fecha del archivo)
        self.extra = ["fuego"]
        self.escena = []                            # fuego o humo a la vista ahora mismo
        self.riesgos = VigilanteRiesgos()
        self.ids, self.reconocer = caras.Identificador(), caras.disponible()
        self.estado, self.error, self.fuente = "parada", None, None
        self.personas, self.fps, self.senal, self.tam = [], 0.0, None, None
        self.eventos, self.n_evento = deque(maxlen=60), 0
        self.jpg, self.n_jpg = None, 0

    # ---- control
    def iniciar(self, fuente):
        self.detener()
        with self.lock:
            self.estado, self.error, self.fuente = "cargando", None, fuente
            self.parar_ev = threading.Event()
            self.hilo = threading.Thread(target=self._bucle, args=(fuente, self.parar_ev), daemon=True)
            self.hilo.start()

    def detener(self):
        h = self.hilo
        self.parar_ev.set()
        if h and h.is_alive():
            h.join(15)
            if h.is_alive():
                raise RuntimeError("La cámara anterior aún no ha respondido. Espera unos segundos.")
        with self.cond:
            self.estado, self.personas, self.jpg, self.escena = "parada", [], None, []
            self.ids.nueva_sesion()  # las caras sin registrar no sobreviven a la sesión
            self.cond.notify_all()

    def _cargar(self):
        if self.pose is None:
            self.pose = cargar_pose()
        self.pose.predictor = None  # tracker limpio en cada sesión
        ruta = DIR_MODELOS / "best.pt"
        mt = ruta.stat().st_mtime if ruta.exists() else None
        if self.clf is None or mt != self.mtime_clf:
            self.clf, self.mtime_clf = cargar_clasificador(device=self.device), mt
        from ultralytics import YOLO
        for nombre, ruta in RUTAS.items():
            mt = ruta.stat().st_mtime if ruta.exists() else None
            if mt != self.modelos.get(nombre, (None, None))[1]:
                self.modelos[nombre] = (YOLO(str(ruta)) if mt else None, mt)

    def _mirar(self, nombre, frame, conf=0.4, **kw):
        """Objetos en la imagen original en color: estos modelos se aprendieron así."""
        m = self.modelos.get(nombre, (None, None))[0]
        if m is None:
            return []
        r = m(frame, verbose=False, device=self.device, conf=conf, **kw)[0]
        return [(r.names[int(c)], float(p), *caja) for c, p, caja in
                zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xywhn.tolist())]

    # ---- bucle principal
    def _bucle(self, fuente, parar):
        cap = None
        try:
            self._cargar()
            cap = cv2.VideoCapture(int(fuente) if str(fuente).isdigit() else str(fuente))
            if not cap.isOpened():
                raise RuntimeError(f"No se puede abrir la cámara {ocultar_clave(fuente)}")
            with self.lock:
                if parar.is_set():
                    return
                self.estado = "activa"
            self._procesar(cap, parar)
            if not parar.is_set():
                raise RuntimeError("La cámara ha dejado de enviar imagen")
        except Exception as e:
            with self.cond:
                if not parar.is_set():
                    self.estado, self.error = "error", ocultar_clave(e)
                    self.personas, self.jpg = [], None
                    self.cond.notify_all()
        finally:
            if cap is not None:
                cap.release()

    def _procesar(self, cap, parar):
        hist, prob, racha, visto = {}, {}, {}, {}
        lim, tiempos, alarmas = Limitador(), deque(maxlen=20), deque(maxlen=20)
        zona, self.riesgos = self.riesgos.zona, VigilanteRiesgos()
        self.riesgos.zona = zona
        t_obj, equipo, telefonos = 0.0, [], []
        desde_escena, visto_escena = {}, {}
        pendientes = []  # eventos de caída a los que aún se añade 1 s posterior
        while not parar.is_set():
            ok, frame = cap.read()
            if not ok:
                return
            if not lim():
                continue
            alto, ancho = frame.shape[:2]
            img = a_infrarrojo(frame)
            res = self.pose.track(img, persist=True, verbose=False, device=self.device)[0]
            ahora, salida = time.time(), []
            tiempos.append(ahora)
            exigido, extra = list(self.exigido), list(self.extra)
            if ahora - t_obj > 0.5:  # objetos: dos veces por segundo basta
                t_obj = ahora
                equipo = self._mirar("epi", frame) if exigido or "carretilla" in extra else []
                telefonos = [d[2:4] for d in self._mirar("objetos", frame, 0.35, classes=[67])] if "movil" in extra else []
                ve = {ESCENA[d[0]] for d in self._mirar("fuego", frame, 0.5, imgsz=512)} if "fuego" in extra else set()
                for k in ("fuego", "humo"):
                    if k in ve:
                        desde_escena.setdefault(k, ahora)
                        visto_escena[k] = ahora
                        if ahora - desde_escena[k] >= 2 and k not in self.escena:
                            self.escena = self.escena + [k]
                            self._evento(k, None, frame)
                    elif ahora - visto_escena.get(k, 0) > 1.6:
                        desde_escena.pop(k, None)
                        if ahora - visto_escena.get(k, 0) > 10:  # no repetir el aviso si parpadea
                            self.escena = [e for e in self.escena if e != k]
            gente = personas_del_resultado(res)
            presentes = {tid for tid, _ in gente}
            for tid, v in gente:
                if tid not in hist:  # ¿ID nuevo para alguien que acaba de perderse ahí mismo? conserva su historia
                    cerca = [(float(np.hypot(*(hist[o][-1][-5:-3] - v[-5:-3]))), o) for o in hist
                             if o not in presentes and ahora - visto[o] < 1.5]
                    if cerca and min(cerca)[0] < 0.2:
                        previo = min(cerca)[1]
                        for d in (hist, prob, racha, visto):
                            if previo in d:
                                d[tid] = d.pop(previo)
                        self.riesgos.heredar(previo, tid)
                        self.ids.heredar(previo, tid)
                        pendientes = [(e, tid if t == previo else t, s) for e, t, s in pendientes]
                h = hist.setdefault(tid, deque(maxlen=BUFFER))
                h.append(v)
                visto[tid] = ahora
                parcial = False
                if len(h) >= VENTANA:
                    win = np.stack(list(h)[-VENTANA:])
                    parcial = not torso_visible(win)
                    if self.clf is not None:
                        with torch.no_grad():
                            x = torch.from_numpy(normalizar_ventana(win))[None].to(self.device)
                            p = float(torch.sigmoid(self.clf(x)))
                    else:
                        p = heuristica(win)
                    prob[tid] = 0.6 * prob.get(tid, p) + 0.4 * p
                    alta = prob[tid] >= self.umbral and not parcial
                    racha[tid] = racha.get(tid, 0) + 1 if alta else 0
                    if racha[tid] == 3:
                        c = v[-5:-3]
                        # el tracker cambia de ID a menudo al caer: no repetir la misma alarma
                        repetida = any(ahora - t < 20 and np.abs(c - c0).max() < 0.2 for t, c0 in alarmas)
                        if not repetida:
                            alarmas.append((ahora, c.copy()))
                            pendientes.append((self._evento("caida", tid, img, prob[tid], list(h)), tid, ahora))
                med, activos, nuevos = self.riesgos.actualizar(
                    tid, v, ancho, alto, ahora, equipo_que_falta(v, equipo, exigido),
                    [k for k, si in (("movil", con_movil(v, telefonos)),
                                     ("carretilla", "carretilla" in extra and cerca_de_carretilla(v, equipo))) if si])
                for k in nuevos:
                    self._evento(k, tid)
                salida.append({"id": int(tid), "prob": round(prob[tid], 3) if tid in prob else None,
                               "alarma": racha.get(tid, 0) >= 3, "parcial": parcial, "riesgos": activos,
                               "angulo": None if med["angulo"] is None else round(med["angulo"]), "_v": v})
            if self.reconocer:
                self.ids.actualizar(frame, gente, ahora)
            for s in salida:
                s["quien"] = self.ids.quien(s["id"]) if self.reconocer else None
            for ev, tid, t in list(pendientes):
                if ahora - t > 1 or tid not in hist:
                    pendientes.remove((ev, tid, t))
                elif visto[tid] == ahora:
                    with self.lock:
                        ev["_seq"] = np.stack(hist[tid])
            for tid in [t for t, s in visto.items() if ahora - s > 5]:
                for d in (hist, prob, racha, visto):
                    d.pop(tid, None)
                self.riesgos.olvidar(tid)
                self.ids.olvidar(tid)
            jpg = self._dibujar(frame, img, salida)
            # una cámara IR entrega imagen sin color
            gris = frame.ndim == 2 or float(np.abs(frame[::8, ::8].astype(int) - frame[::8, ::8, :1]).mean()) < 1.5
            with self.cond:
                if parar.is_set():
                    return
                self.personas = [{k: x for k, x in s.items() if k != "_v"} for s in salida]
                self.senal, self.tam = "monocroma" if gris else "color", [ancho, alto]
                self.fps = (len(tiempos) - 1) / max(tiempos[-1] - tiempos[0], 1e-3)
                self.jpg, self.n_jpg = jpg, self.n_jpg + 1
                self.cond.notify_all()

    def _dibujar(self, frame, img, salida):
        if self.vista == "visible":
            vis = frame.copy() if frame.ndim == 3 else img.copy()
        elif self.vista == "infrarrojo":
            vis = img.copy()
        else:
            vis = cv2.applyColorMap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)
        H, W = vis.shape[:2]
        for s in salida:
            v = s["_v"]
            xy, c = v[: N_KP * 2].reshape(N_KP, 2) * [W, H], v[N_KP * 2: N_KP * 3]
            col = (60, 80, 255) if s["alarma"] else (60, 170, 255) if s["riesgos"] else (240, 240, 235)
            for a, b in HUESOS:
                if min(c[a], c[b]) > 0.4:
                    cv2.line(vis, tuple(map(int, xy[a])), tuple(map(int, xy[b])), col, 2, cv2.LINE_AA)
            cx, cy, w, h = v[N_KP * 3: N_KP * 3 + 4]
            x0, y0, x1, y1 = [int(t) for t in ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)]
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 3 if s["alarma"] else 1, cv2.LINE_AA)
            cv2.putText(vis, s["quien"] or f"ID {s['id']}", (x0 + 6, max(y0, 0) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        return cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    def _evento(self, tipo, tid, img=None, p=None, seq=None):
        foto = None
        DIR_LOGS.mkdir(exist_ok=True)
        if img is not None:
            foto = f"{tipo}_{time.strftime('%Y%m%d_%H%M%S')}" + ("" if tid is None else f"_id{tid}") + ".jpg"
            cv2.imwrite(str(DIR_LOGS / foto), img)
        with self.lock:
            self.n_evento += 1
            ev = {"n": self.n_evento, "tipo": tipo, "hora": time.strftime("%H:%M:%S"), "persona": None if tid is None else int(tid),
                  "quien": self.ids.quien(tid) if self.reconocer and tid is not None else None,
                  "texto": "Posible caída" if tipo == "caida" else TEXTO[tipo], "etiqueta": None,
                  "prob": None if p is None else round(p, 3), "foto": foto,
                  "_seq": None if seq is None else np.stack(seq)}
            self.eventos.appendleft(ev)
            linea = {k: x for k, x in ev.items() if k != "_seq"} | {"fecha": time.strftime("%Y-%m-%d")}
        with (DIR_LOGS / "eventos_web.jsonl").open("a") as f:
            f.write(json.dumps(linea, ensure_ascii=False) + "\n")
        return ev

    # ---- para la web
    def etiquetar(self, n, etiqueta):
        with self.lock:
            ev = next((e for e in self.eventos if e["n"] == n), None)
            if ev is None or ev["_seq"] is None:
                raise ValueError("Ese aviso ya no está disponible")
            if ev["etiqueta"]:
                raise ValueError("Ese aviso ya está etiquetado")
            guardar_clip(ev["_seq"], 1 if etiqueta == "caida" else 0, "web")
            ev["etiqueta"] = etiqueta

    def foto(self):
        with self.lock:
            return {"estado": self.estado, "error": self.error, "umbral": self.umbral, "vista": self.vista,
                    "fuente": None if self.fuente is None else ocultar_clave(self.fuente),
                    "fps": round(self.fps, 1) if self.estado == "activa" else 0, "senal": self.senal, "tam": self.tam,
                    "zona": self.riesgos.zona, "exigido": self.exigido, "extra": self.extra,
                    "escena": self.escena if self.estado == "activa" else [],
                    "reconocer": self.reconocer, "identidades": self.ids.lista(), "personas": self.personas,
                    "clasificador": "modelo" if self.clf is not None else "regla",
                    "eventos": [{k: x for k, x in e.items() if k != "_seq"} for e in self.eventos]}


motor = Motor()


def datos_modelo():
    clips, publicos = {"caida": 0, "normal": 0}, {"caida": 0, "normal": 0}
    for p in DIR_CLIPS.glob("*.npz"):
        (publicos if p.name.startswith(("urfd_", "cauca_", "gmdcsa_")) else clips)["caida" if p.stem.endswith("caida") else "normal"] += 1
    notas = {}
    for n in ("prueba", "epi", "fuego"):
        try:
            notas[n] = json.loads((DIR_MODELOS / f"{n}.json").read_text())
        except (OSError, ValueError):
            notas[n] = None
    hist = DIR_LOGS / "historial.csv"
    filas = list(csv.DictReader(hist.open())) if hist.exists() else []
    try:
        activo = subprocess.run(["systemctl", "--user", "is-active", SERVICIO], capture_output=True, text=True,
                                timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        activo = "desconocido"
    return {"clips": clips, "publicos": publicos, **notas, "hay": {k: r.exists() for k, r in RUTAS.items()},
            "historial": filas[-60:], "noches": len(filas),
            "entrenando": activo in ("active", "activating"),
            "alarmas_guardadas": len(list(DIR_LOGS.glob("caida_*.jpg")))}


class Peticion(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    permitidos = set()

    def log_message(self, *a):
        pass

    def _responder(self, cuerpo, tipo="application/json", codigo=200):
        if not isinstance(cuerpo, bytes):
            cuerpo = json.dumps(cuerpo, ensure_ascii=False).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(cuerpo)

    def _autorizada(self):
        """Impide que otra web abierta en el navegador use la cámara a través de este servidor."""
        origen = self.headers.get("Origin")
        ok = (self.headers.get("Host") in self.permitidos
              and self.headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin")
              and (origen is None or origen.removeprefix("http://") in self.permitidos))
        if not ok:
            self.close_connection = True
            self._responder({"error": "Origen no permitido"}, codigo=403)
        return ok

    def do_GET(self):
        ruta = urlsplit(self.path).path
        # la página se puede abrir desde un enlace externo; la API no
        if ruta == "/" and self.headers.get("Host") in self.permitidos:
            return self._archivo(DIR_WEB / "index.html")
        if not self._autorizada():
            return
        if ruta == "/api/modelo":
            return self._responder(datos_modelo())
        if ruta == "/api/estado":
            return self._responder(motor.foto())
        if ruta == "/api/eventos":
            return self._sse()
        if ruta == "/api/video":
            return self._video()
        m = re.fullmatch(r"/api/foto/((?:caida|fuego|humo)_\w+\.jpg)", ruta)
        self._archivo(DIR_LOGS / m[1] if m else DIR_WEB / ruta.lstrip("/"), DIR_LOGS if m else DIR_WEB)

    def _archivo(self, p, base=DIR_WEB):
        p = Path(p).resolve()
        if not p.is_relative_to(base.resolve()) or not p.is_file() or p.suffix not in TIPOS:
            return self._responder({"error": "No encontrado"}, codigo=404)
        self._responder(p.read_bytes(), TIPOS[p.suffix])

    def _flujo(self, tipo):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def _sse(self):
        self._flujo("text/event-stream")
        try:
            while True:
                self.wfile.write(f"data: {json.dumps(motor.foto(), ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.2)
        except OSError:
            pass

    def _video(self):
        self._flujo("multipart/x-mixed-replace; boundary=f")
        ultimo = -1
        try:
            while True:
                with motor.cond:
                    motor.cond.wait_for(lambda: motor.n_jpg != ultimo or motor.estado in ("parada", "error"), 5)
                    if motor.estado in ("parada", "error"):
                        return
                    jpg, nuevo = motor.jpg, motor.n_jpg != ultimo
                    ultimo = motor.n_jpg
                if jpg and nuevo:
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpg), jpg))
        except OSError:
            pass

    def do_POST(self):
        if not self._autorizada():
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 4096 or not self.headers.get("Content-Type", "").startswith("application/json"):
                self.close_connection = True
                raise ValueError("Petición no válida")
            d = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(d, dict):
                raise ValueError("Petición no válida")
            self._accion(urlsplit(self.path).path, d)
        except (ValueError, KeyError, TypeError, RuntimeError) as e:
            return self._responder({"error": str(e) or "Petición no válida"}, codigo=400)
        self._responder(motor.foto())

    def _accion(self, ruta, d):
        if ruta == "/api/camara":
            if d.get("accion") == "parar":
                return motor.detener()
            f = str(d.get("fuente", "0")).strip()
            if not re.fullmatch(r"\d{1,2}|(rtsp|https?)://\S+", f):
                raise ValueError("Escribe un número de cámara (0, 1…) o una dirección rtsp:// o http://")
            return motor.iniciar(f)
        if ruta == "/api/etiqueta":
            if d.get("etiqueta") not in ("caida", "falsa"):
                raise ValueError("Etiqueta no válida")
            return motor.etiquetar(int(d["n"]), d["etiqueta"])
        if ruta == "/api/ajustes":
            if "umbral" in d:
                motor.umbral = min(max(float(d["umbral"]), 0.3), 0.95)
            if "extra" in d:
                motor.extra = [k for k in EXTRA if k in d["extra"]]
            if "exigido" in d:
                motor.exigido = [k for k in EPI if k in d["exigido"]]
            if "reconocer" in d:
                if d["reconocer"] and not caras.disponible():
                    raise ValueError("Faltan los modelos de cara en models/")
                motor.reconocer = bool(d["reconocer"])
                if not motor.reconocer:
                    motor.ids.nueva_sesion()
            if d.get("vista") in VISTAS:
                motor.vista = d["vista"]
            if "zona" in d:
                z = d["zona"]
                if z is not None:
                    z = [min(max(float(t), 0.0), 1.0) for t in z]
                    if len(z) != 4 or z[2] - z[0] < 0.02 or z[3] - z[1] < 0.02:
                        raise ValueError("La zona es demasiado pequeña")
                motor.riesgos.zona = z
            return
        if ruta == "/api/persona":
            if d.get("accion") == "borrar":
                return motor.ids.borrar(str(d["id"]))
            if d.get("consentimiento") is not True:
                raise ValueError("Hace falta el permiso de la persona")
            pid = motor.ids.registrar(str(d["id"]), d.get("nombre", ""))
            with motor.lock:  # los avisos ya emitidos pasan a su ID definitivo
                for e in motor.eventos:
                    if e["quien"] == d["id"]:
                        e["quien"] = pid
            return
        if ruta == "/api/entrenar":
            r = subprocess.run(["systemctl", "--user", "start", "--no-block", SERVICIO], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("No se pudo iniciar el entrenamiento: " + r.stderr.strip()[:200])
            return
        raise ValueError("Acción desconocida")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--fuente", help="enciende esta cámara (o archivo de vídeo) al arrancar")
    args = ap.parse_args()
    Peticion.permitidos = {f"127.0.0.1:{args.puerto}", f"localhost:{args.puerto}"}
    srv = ThreadingHTTPServer(("127.0.0.1", args.puerto), Peticion)
    srv.daemon_threads = True
    if args.fuente:
        motor.iniciar(args.fuente)
    print(f"Web lista en http://127.0.0.1:{args.puerto}   (Ctrl+C para salir)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        motor.detener()


if __name__ == "__main__":
    main()
