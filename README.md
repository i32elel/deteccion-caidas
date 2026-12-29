# Detección de caídas y riesgos laborales

Web y detector que avisan cuando una persona se cae, con una cámara normal o infrarroja.
YOLO26n-pose extrae el esqueleto de cada persona y una red GRU decide si los últimos
2 segundos de movimiento son una caída. También vigila posturas de riesgo, zonas
restringidas y equipo de protección.

## Arrancar la web

```bash
python3 -m venv .venv
.venv/bin/pip install ultralytics lap
.venv/bin/python servidor.py
```

Abre http://127.0.0.1:8765. El servidor solo escucha en tu ordenador y la cámara no se
enciende hasta que lo pides. La web necesita `servidor.py`: no funciona completa en
GitHub Pages.

## Resultados

En 21 vídeos de prueba que no se usan para entrenar: 8 de 9 caídas detectadas y 3 falsas
alarmas en 12 vídeos normales. Es una muestra pequeña; no es un dispositivo médico ni de
seguridad certificado.

## Qué no está en el repositorio

- Los vídeos, clips, registros y datos de caras (`data/`, `logs/`).
- Los modelos YOLO base: Ultralytics los descarga la primera vez.
- Los modelos de cara, opcionales. Descarga `face_detection_yunet_2023mar.onnx` y
  `face_recognition_sface_2021dec.onnx` de [OpenCV Zoo](https://github.com/opencv/opencv_zoo)
  y ponlos en `models/`.

La guía completa (entrenar, importar datos, usar otra cámara) está en [LEEME.md](LEEME.md).

## Datos y software de terceros

- UR Fall Detection (CC BY-NC-SA 4.0, uso no comercial). Kwolek y Kepski, 2014.
- CAUCAFall y GMDCSA-24.
- Construction-PPE, de Ultralytics (CC BY 4.0).
- Ultralytics YOLO (AGPL-3.0).
