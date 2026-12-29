"""Entrena el detector de equipos de protección (EPI) con Construction-PPE (CC BY 4.0).

Deja el mejor modelo en models/epi.pt y su nota con imágenes nunca vistas en models/epi.json.
"""
import argparse
import json
import shutil
import time

import yaml
from ultralytics import YOLO

from comun import DIR_MODELOS, RAIZ

DATOS = RAIZ / "data/externos/ppe/construction-ppe"
CLASES = ["helmet", "gloves", "vest", "boots", "goggles", "Person", "no_helmet", "no_goggle", "no_gloves",
          "no_boots", "forklift", "no_vest"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--lote", type=int, default=8)
    a = ap.parse_args()
    conf = DATOS / "datos.yaml"
    # el conjunto no trae grupo de prueba: la mitad de su validación se aparta para la nota final
    fotos = sorted((DATOS / "images" / "val").iterdir())
    for nombre, grupo in (("valida.txt", fotos[::2]), ("prueba.txt", fotos[1::2])):
        (DATOS / nombre).write_text("\n".join(map(str, grupo)))
    conf.write_text(yaml.safe_dump({"path": str(DATOS), "train": "images/train", "val": "valida.txt",
                                    "test": "prueba.txt", "names": dict(enumerate(CLASES))}))
    m = YOLO("yolo26n.pt")
    m.train(data=str(conf), epochs=a.epocas, imgsz=640, batch=a.lote, workers=4, patience=20, plots=False,
            project=str(RAIZ / "runs"), name="epi", exist_ok=True, verbose=False)
    mejor = RAIZ / "runs" / "epi" / "weights" / "best.pt"
    r = YOLO(str(mejor)).val(data=str(conf), split="test", batch=a.lote, plots=False, verbose=False)
    clases = {CLASES[int(c)]: {"precision": float(r.box.p[i]), "recall": float(r.box.r[i]), "ap50": float(r.box.ap50[i])}
              for i, c in enumerate(r.box.ap_class_index)}
    shutil.copy(mejor, DIR_MODELOS / "epi.pt")
    (DIR_MODELOS / "epi.json").write_text(json.dumps(
        {"fecha": time.strftime("%Y-%m-%d %H:%M"), "map50": float(r.box.map50), "clases": clases}, indent=2))
    print(json.dumps(clases, indent=1), "mAP50", r.box.map50)
