"""Entrena el detector de fuego y humo con D-Fire (Venâncio et al., 2022).

Usa una parte de sus fotos de entrenamiento para que quepa en un portátil. La nota final
sale de fotos de su grupo de prueba, que no se usan antes. Deja models/fuego.pt y fuego.json.
"""
import argparse
import json
import random
import shutil
import time

import yaml
from ultralytics import YOLO

from comun import DIR_MODELOS, RAIZ

DATOS = RAIZ / "data" / "externos" / "dfire" / "dfire_yolo"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--fotos", type=int, default=5000)
    a = ap.parse_args()
    rng = random.Random(0)
    for grupo, n in (("train", a.fotos), ("val", 700), ("test", 1500)):
        fotos = sorted((DATOS / grupo / "images").iterdir())
        elegidas = rng.sample(fotos, min(n, len(fotos)))
        (DATOS / f"lista_{grupo}.txt").write_text("\n".join(map(str, elegidas)))
    conf = DATOS / "datos.yaml"
    conf.write_text(yaml.safe_dump({"path": str(DATOS), "train": "lista_train.txt", "val": "lista_val.txt",
                                    "test": "lista_test.txt", "names": {0: "smoke", 1: "fire"}}))
    m = YOLO("yolo26n.pt")
    m.train(data=str(conf), epochs=a.epocas, imgsz=512, batch=12, workers=6, plots=False,
            project=str(RAIZ / "runs"), name="fuego", exist_ok=True, verbose=False)
    mejor = RAIZ / "runs" / "fuego" / "weights" / "best.pt"
    r = YOLO(str(mejor)).val(data=str(conf), split="test", imgsz=512, batch=12, plots=False, verbose=False)
    nombres = {0: "humo", 1: "fuego"}
    clases = {nombres[int(c)]: {"precision": float(r.box.p[i]), "recall": float(r.box.r[i]), "ap50": float(r.box.ap50[i])}
              for i, c in enumerate(r.box.ap_class_index)}
    shutil.copy(mejor, DIR_MODELOS / "fuego.pt")
    (DIR_MODELOS / "fuego.json").write_text(json.dumps(
        {"fecha": time.strftime("%Y-%m-%d %H:%M"), "map50": float(r.box.map50), "clases": clases}, indent=2))
    print(json.dumps(clases, indent=1), "mAP50", r.box.map50)
