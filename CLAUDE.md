# Detección de caídas (TFG)

Detecta caídas de personas por cámara normal o infrarroja. YOLO26n-pose extrae el esqueleto y una GRU
clasifica los últimos 2 s como caída o normal. Fase 1: portátil (RTX 3050, 4 GB). Fase 2: robot pequeño
que identifique a cada persona de la sala; evita soluciones que no se puedan llevar a hardware embebido.

Guía de uso completa: `LEEME.md` (español). `README.md` y `GUIDE.md` (versión corta) están en inglés.

## Reglas

- Código, comentarios, textos de la web y `LEEME.md` en español; `README.md`, `GUIDE.md` y commits en inglés.
  Si cambia el uso de un script, actualizar `LEEME.md` y `GUIDE.md`.
- Licencia AGPL-3.0: conservar `LICENSE` y el aviso de autoría de `README.md`.
- `data/prueba` es el examen independiente: nunca entrenar con él, ni elegir el modelo o el umbral mirando
  su nota. El reparto de CAUCAFall y GMDCSA-24 es por persona; no mezclar personas entre `data/clips` y
  `data/prueba`.
- `data/`, `logs/` y `runs/` contienen vídeos, fotos y datos biométricos (`data/caras/personas.json`).
  No se suben a git ni a servicios externos. Solo se registra la cara de quien da permiso.
- El servidor escucha solo en `127.0.0.1` y comprueba `Host` y `Origin`. No relajar ninguna de las dos cosas.
- No borrar ni sobrescribir clips o modelos sin preguntar: no están en git, salvo `models/best.pt` y
  `models/epi.pt`.
- Los resultados se cuentan con sus límites: la muestra de prueba es pequeña y el F1 de
  `logs/historial.csv` incluye caídas sintéticas. Para la memoria, usar `evaluar_prueba.py`.
- Los datos públicos hay que citarlos. UR Fall Detection es de uso no comercial.

## Comandos

Desde la raíz del proyecto, siempre con `.venv/bin/python` (Python 3.10):

```bash
.venv/bin/python servidor.py                       # web en http://127.0.0.1:8765
.venv/bin/python servidor.py --fuente video.mp4    # la web con un vídeo en lugar de la cámara
.venv/bin/python detectar.py                       # detector de escritorio
.venv/bin/python entrenar.py --epocas 10           # entrenamiento corto; puede sustituir best.pt
.venv/bin/python evaluar_prueba.py                 # examen independiente; reescribe models/prueba.json
.venv/bin/python generar_demo.py                   # regenera web/demo.json con el modelo en uso
```

No hay tests automáticos ni linter. Para comprobar un cambio, ejecuta el script afectado.
La cámara solo la puede usar un programa a la vez: `detectar.py` o la web.

## Arquitectura

- `comun.py`: pose, paso a gris con CLAHE, normalización, modelo y `Limitador`. Lo usan todos los demás.
- `detectar.py`: detector en vivo con ventana. `servidor.py` importa de aquí `BUFFER` y `heuristica`.
- `servidor.py`: servidor HTTP de la biblioteca estándar. `Motor` es el hilo de cámara e IA y `Peticion`
  atiende la API. La página es `web/index.html`, sin compilación.
- `riesgos.py`: posturas, zona restringida, EPI, carretillas y móvil. `caras.py`: identificación por cara.
- `entrenar.py`: entrena y compara con el modelo actual sobre la misma validación.
- `importar_*.py`: convierten vídeos en clips. `entrenar_epi.py` y `entrenar_fuego.py`: modelos YOLO aparte.

## Detalles que no se ven a simple vista

- Todo va a 15 fps con ventanas de 30 fotogramas (`FPS`, `VENTANA`). Cambiar esto, `N_FEAT` o
  `normalizar_ventana` invalida los modelos; cambiar FPS o `N_FEAT` invalida también los clips guardados.
- Toda imagen pasa por `a_infrarrojo` antes de la pose, al importar y en vivo. Los modelos de protección
  necesitan el color original.
- La regla de aviso (suavizado 0,6/0,4, umbral 0,7 y 3 fotogramas seguidos) está repetida en
  `detectar.py`, `servidor.py` y `evaluar_prueba.py`. Si cambia en uno, cambia en los tres.
- La validación se decide con el hash MD5 del nombre del clip: renombrar un clip puede cambiarlo de grupo.
- `entrenar-caidas.timer` (systemd de usuario) ejecuta `entrenamiento_diario.sh` a las 03:00 o al encender
  el portátil. Puede cambiar `models/best.pt`, que está en git: no incluirlo sin querer en un commit.
- Tras poner en uso un modelo nuevo, ejecutar `evaluar_prueba.py` y `generar_demo.py` y actualizar las
  cifras de `README.md`. El entrenamiento nocturno no lo hace.
- IDs de la web: `T` es temporal y vive en memoria; `P` es una persona registrada.
