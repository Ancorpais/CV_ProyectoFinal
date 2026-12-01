"""Exportamos el detector entrenado para ejecutarlo en el navegador."""

import hashlib
import json
from pathlib import Path

import onnx
from ultralytics import YOLO


if __name__ == "__main__":
    carpeta = Path(__file__).resolve().parent / "space"
    config = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
    pesos = carpeta / "modelo.pt"
    # Comprobamos que exportamos los mismos pesos que evaluamos en el notebook.
    if hashlib.sha256(pesos.read_bytes()).hexdigest() != config["sha256"]:
        raise ValueError("La huella de modelo.pt difiere de la registrada en config.json.")
    # Incluimos la supresión de cajas repetidas y conservamos la confianza mínima del selector.
    archivo = YOLO(str(pesos)).export(format="onnx", imgsz=config["lado_modelo"], batch=1,
                                      opset=17, simplify=False, dynamic=False, nms=True,
                                      conf=0.05, iou=config["iou_nms"], max_det=300, device="cpu")
    onnx.checker.check_model(archivo)
    print(f"Guardamos y validamos {Path(archivo).name}.")
