# Detección de caídas con IA

Detecta caídas de personas con la cámara del portátil (y más adelante con cámaras infrarrojas
y en un robot). El modelo se reentrena solo cada noche con los datos que vayas guardando.

**Cómo funciona:** la cámara detecta el esqueleto de cada persona (modelo YOLO26n-pose) →
se guardan los últimos 2 segundos de movimiento → una red neuronal pequeña (GRU) decide
"caída" o "normal". La imagen se pasa siempre a gris con contraste mejorado, así lo aprendido
sirve igual con una cámara normal o infrarroja.

> Todos los comandos se ejecutan desde la carpeta del proyecto:
> ```
> cd ~/deteccion_caidas
> ```

---

## Índice
1. [Primera vez: comprobar que todo está listo](#1-primera-vez-comprobar-que-todo-está-listo)
2. [Usar el detector con la cámara](#2-usar-el-detector-con-la-cámara)
3. [Conseguir datos para entrenar](#3-conseguir-datos-para-entrenar)
4. [INICIAR el entrenamiento](#4-iniciar-el-entrenamiento)
5. [PARAR el entrenamiento](#5-parar-el-entrenamiento)
6. [Entrenamiento automático diario](#6-entrenamiento-automático-diario)
7. [Ver los resultados: ¿está mejorando?](#7-ver-los-resultados-está-mejorando)
8. [Volver a un modelo anterior](#8-volver-a-un-modelo-anterior)
9. [Usar una cámara infrarroja u otra cámara](#9-usar-una-cámara-infrarroja-u-otra-cámara)
10. [Borrar datos o empezar de cero](#10-borrar-datos-o-empezar-de-cero)
11. [Problemas frecuentes](#11-problemas-frecuentes)
12. [Estructura de archivos](#12-estructura-de-archivos)
13. [Siguiente fase: el robot](#13-siguiente-fase-el-robot)
14. [La web](#14-la-web)

---

## 1. Primera vez: comprobar que todo está listo

Ya está instalado. Para comprobarlo:

```
.venv/bin/python -c "import ultralytics, torch; print('OK', torch.cuda.is_available())"
```

Debe mostrar `OK True` (`True` = se usa la tarjeta gráfica NVIDIA).

Si alguna vez hay que reinstalar el entorno:

```
python3 -m venv --system-site-packages .venv
.venv/bin/pip install ultralytics lap
```

---

## 2. Usar el detector con la cámara

```
.venv/bin/python detectar.py
```

Se abre una ventana con cada persona en un recuadro: **verde** = normal, **rojo** = posible caída.
Cada persona tiene un **ID** y su probabilidad de caída (de 0 a 1).

| Tecla | Qué hace |
|-------|----------|
| **c** | "Sí, ha habido una caída" → guarda los últimos 4 s como **CAÍDA** |
| **x** | "Falsa alarma" → guarda como **NORMAL** (el modelo aprende de su error) |
| **n** | Guarda el movimiento actual de todos como **NORMAL** |
| **q** | Salir |

Cuando detecta una caída, guarda una foto en `logs/caida_FECHA_idN.jpg`.

Opciones útiles:

```
.venv/bin/python detectar.py --umbral 0.8        # menos sensible (menos falsas alarmas)
.venv/bin/python detectar.py --umbral 0.5        # más sensible
.venv/bin/python detectar.py --auto-normal 0     # no guardar movimiento normal automáticamente
.venv/bin/python detectar.py --sin-ventana       # sin ventana (solo mensajes en la terminal)
```

---

## 3. Conseguir datos para entrenar

**Sin datos no aprende.** Hasta que haya un modelo entrenado, el detector usa una regla simple.

### Opción A: grabar con la cámara (la más fácil)
1. Abre `detectar.py`.
2. Simula una caída **en un sitio seguro (colchón, colchoneta)**.
3. Justo después, pulsa **c**.
4. Repítelo con caídas variadas: hacia delante, hacia atrás, de lado, despacio, rápido, desde una silla…
5. Graba también cosas parecidas que **no** son caídas y pulsa **n**: sentarte, agacharte, tumbarte
   despacio en la cama, recoger algo del suelo.

**Mínimo recomendado:** 20 caídas y 20 clips normales. Con 100 o más de cada, mucho mejor.

### Opción B: añadir vídeos
Copia vídeos (`.mp4`, `.avi`, `.mov`, `.mkv`…) en:

```
data/videos/caida/    ← vídeos cortos (2–10 s) donde alguien se cae
data/videos/normal/   ← andar, sentarse, agacharse, tumbarse...
```

Valen vídeos normales, infrarrojos o térmicos. Se importan solos cada noche o a mano:

```
.venv/bin/python importar_videos.py
```

### Ver cuántos datos tienes
```
ls data/clips | grep -c caida      # número de caídas
ls data/clips | grep -c normal     # número de clips normales
```

---

## 4. INICIAR el entrenamiento

### Entrenar ahora mismo (a mano)
```
.venv/bin/python entrenar.py
```

Más rápido (para probar) o más largo (para mejorar):
```
.venv/bin/python entrenar.py --epocas 10
.venv/bin/python entrenar.py --epocas 80
```

Sin las caídas sintéticas (cuando ya tengas muchas caídas reales):
```
.venv/bin/python entrenar.py --sin-sinteticas
```

### Hacer lo mismo que el entrenamiento nocturno (importar vídeos + entrenar)
```
./entrenamiento_diario.sh
```
o lanzarlo como servicio en segundo plano:
```
systemctl --user start entrenar-caidas.service
```

### Ver si está entrenando ahora
```
systemctl --user status entrenar-caidas.service
tail -f logs/diario_$(date +%Y%m%d).log      # ver el progreso en directo (Ctrl+C para dejar de mirar)
```

> Tarda unos minutos con la GPU. Si `detectar.py` está abierto a la vez, va algo más lento.
> Cuando termina, `detectar.py` usa el modelo nuevo **la próxima vez que lo abras**.

---

## 5. PARAR el entrenamiento

### Si lo lanzaste a mano en la terminal
Pulsa **Ctrl + C**.

### Si se está ejecutando en segundo plano (el automático o con `systemctl start`)
```
systemctl --user stop entrenar-caidas.service
```

### Si no sabes cómo se lanzó
```
pkill -f entrenar.py
```

> **Pararlo es seguro:** el modelo en uso (`models/best.pt`) solo se sustituye al final de
> un entrenamiento completo. Si lo paras a medias, se sigue usando el modelo anterior.

### Parar el entrenamiento automático diario (que no vuelva a ejecutarse)
```
systemctl --user disable --now entrenar-caidas.timer
```

### Volver a activarlo
```
systemctl --user enable --now entrenar-caidas.timer
```

---

## 6. Entrenamiento automático diario

Se ejecuta **cada día a las 03:00**. Si el portátil estaba apagado a esa hora, se ejecuta al
encenderlo. Cada noche:
1. Importa los vídeos nuevos de `data/videos/`.
2. Entrena un modelo nuevo con todos los datos.
3. Lo compara con el modelo actual **con los mismos datos de prueba**.
4. Solo lo pone en uso si es **igual o mejor**. Nunca empeora de un día para otro.

### Ver cuándo será la próxima ejecución
```
systemctl --user list-timers entrenar-caidas.timer
```

### Cambiar la hora
Edita el archivo:
```
nano ~/.config/systemd/user/entrenar-caidas.timer
```
Cambia la línea `OnCalendar=*-*-* 03:00:00` (por ejemplo, `*-*-* 14:30:00`) y después:
```
systemctl --user daemon-reload
systemctl --user restart entrenar-caidas.timer
```

---

## 7. Ver los resultados: ¿está mejorando?

### Historial de todos los días
```
column -s, -t logs/historial.csv
```

| Columna | Significado |
|---------|-------------|
| `f1` | Nota global del modelo, de 0 a 1 (más alto = mejor) |
| `precision` | De las alarmas, cuántas eran caídas de verdad (baja = muchas falsas alarmas) |
| `recall` | De las caídas reales, cuántas detectó (baja = se le escapan caídas) |
| `f1_anterior` | Nota del modelo que había antes |
| `promovido` | `True` = el modelo nuevo se puso en uso |

Para detectar caídas, lo más importante es que el **recall** sea alto (que no se escape ninguna).

### Último entrenamiento en detalle
```
cat models/ultimo_entrenamiento.json
```

### Registro de una noche concreta
```
cat logs/diario_20261209.log
```

> Ojo: al principio, con pocos datos, las notas pueden salir muy altas (incluso 1.0) y no
> significar mucho. Se vuelven fiables cuando hay bastantes datos reales y variados.

---

## 8. Volver a un modelo anterior

Todos los modelos se guardan con su fecha en `models/`:
```
ls models/
```
Para usar uno en concreto:
```
cp models/caidas_20261209_0300.pt models/best.pt
```

---

## 9. Usar una cámara infrarroja u otra cámara

```
.venv/bin/python detectar.py --camara 1                              # segunda cámara USB
.venv/bin/python detectar.py --camara rtsp://usuario:clave@IP/stream # cámara IP / de vigilancia
.venv/bin/python detectar.py --camara http://IP_DEL_ROBOT:81/stream  # ESP32-CAM (robot)
```

Ver qué cámaras tiene el ordenador:
```
ls /dev/video*
```

Las cámaras IR de visión nocturna (850/940 nm) y muchas cámaras de vigilancia con modo
nocturno funcionan directamente. No hace falta cambiar nada en el código.

---

## 10. Borrar datos o empezar de cero

Borrar un clip mal etiquetado (por ejemplo, si pulsaste **c** sin querer):
```
ls -t data/clips | head        # los más recientes primero
rm data/clips/NOMBRE_DEL_CLIP.npz
```

Borrar todos los clips guardados automáticamente:
```
rm data/clips/*_auto_*.npz
```

Empezar de cero (**borra todos los datos y modelos**):
```
rm -f data/clips/*.npz data/clips/_importados.json models/*.pt models/*.json logs/historial.csv
```

---

## 11. Problemas frecuentes

| Problema | Solución |
|----------|----------|
| `No se puede abrir la cámara` | Cierra otros programas que la usen (Zoom, navegador). Prueba `--camara 1`. |
| Muchas falsas alarmas | Pulsa **x** cada vez y sube el umbral: `--umbral 0.8`. |
| No detecta caídas reales | Graba más caídas (**c**) y baja el umbral: `--umbral 0.5`. |
| `faltan datos ... Hoy no se entrena` | Necesitas al menos 3 clips normales. Mira el apartado 3. |
| No sabe a quién etiquetar con c/x | Usa la persona con la probabilidad más alta. Graba de una en una. |
| Muy lento | Comprueba que se usa la GPU (apartado 1, debe salir `True`). |
| ¿Ha entrenado esta noche? | `cat logs/diario_$(date +%Y%m%d).log` |

---

## 12. Estructura de archivos

```
deteccion_caidas/
├── detectar.py              ← detector en vivo + guardar datos (c / x / n)
├── entrenar.py              ← entrenamiento
├── importar_videos.py       ← convierte vídeos en datos de entrenamiento
├── comun.py                 ← código compartido (pose, infrarrojo, modelo)
├── entrenamiento_diario.sh  ← lo que se ejecuta cada noche
├── data/
│   ├── clips/               ← datos de entrenamiento (esqueletos, no imágenes)
│   └── videos/caida|normal  ← pon aquí tus vídeos
├── models/
│   ├── best.pt              ← modelo en uso
│   └── caidas_FECHA.pt      ← todas las versiones
└── logs/                    ← historial, registros y fotos de las alarmas
```

Privacidad: los datos de entrenamiento guardan **solo las posiciones del esqueleto**, no
imágenes de las personas. Solo se guarda una foto cuando salta una alarma.

---

## 13. Siguiente fase: el robot

Plan barato: **ESP32-CAM sin filtro IR + LEDs infrarrojos de 850 nm + chasis de 2 ruedas**
(unos 30–40 €). El robot envía el vídeo por WiFi y el portátil ejecuta la IA:
```
.venv/bin/python detectar.py --camara http://IP_DEL_ROBOT:81/stream
```

Pendiente:
- Código del ESP32-CAM (vídeo por WiFi + control de motores).
- Identificar a cada persona de la sala de forma estable (ahora el ID se pierde si la persona
  sale de la imagen): re-identificación por apariencia o reconocimiento facial, con el
  consentimiento de las personas.
- Más adelante, si hace falta que funcione sin portátil: una placa con IA (Raspberry Pi 5,
  Jetson Orin Nano…).

---

## 14. La web

```
.venv/bin/python servidor.py
```
Abre http://127.0.0.1:8765. Se cierra con **Ctrl + C**. Solo funciona en este ordenador.

- **Monitor:** enciende la cámara, muestra personas y avisos, y guarda tus respuestas
  («Es una caída» / «Falsa alarma») como datos de entrenamiento.
- **Vistas:** visible, infrarrojo (lo que ve la IA) y falso térmico (solo colores, no mide temperatura).
- **Riesgos laborales** (`riesgos.py`): tronco a más de 60° (4 s), manos por encima de la cabeza (5 s),
  persona tumbada inmóvil (10 s) y zona restringida dibujada sobre el vídeo.
- Los avisos quedan en `logs/eventos_web.jsonl`; las fotos de caídas, en `logs/`.
- No abras `detectar.py` y la cámara de la web a la vez: solo uno puede usarla.
- Tras entrenar un modelo nuevo, actualiza la curva de la portada: `.venv/bin/python generar_demo.py`

### Identificar a cada persona por la cara (`caras.py`)
- **T1, T2…**: persona sin registrar. El ID vive solo en memoria y se borra al apagar la cámara.
- **P1, P2…**: persona registrada desde el monitor. El ID es siempre el mismo.
- Se guardan 128 números por lectura, no fotos, en `data/caras/personas.json`. Son datos
  biométricos (RGPD): registra solo a quien dé su permiso, y bórralo si lo pide (botón **Borrar**).
- La cara debe medir al menos 45 píxeles de ancho y verse de frente o casi. No está probado con infrarrojo.
- Modelos de OpenCV Zoo: YuNet y SFace (Apache 2.0).

### Modelos y notas
- **Caídas** (`models/best.pt`): `.venv/bin/python evaluar_prueba.py` lo examina con `data/prueba/`,
  vídeos que nunca se usan para entrenar. Ejecútalo después de cada entrenamiento importante para
  actualizar la nota de la web. No elijas el umbral mirando esa nota: dejaría de ser independiente.
- **Protección** (`models/epi.pt`): `.venv/bin/python entrenar_epi.py` lo vuelve a entrenar.
  Necesita imagen en color.

### Datos públicos usados (hay que citarlos en la memoria)
- UR Fall Detection, CC BY-NC-SA 4.0, solo uso no comercial. B. Kwolek, M. Kepski, «Human fall
  detection on embedded platform using depth maps and wireless accelerometer», Computer Methods
  and Programs in Biomedicine 117(3), 2014, 489-501. Importado con `importar_urfd.py`.
- Construction-PPE, Ultralytics, CC BY 4.0.
