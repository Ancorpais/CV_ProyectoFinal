"""Exportamos el detector entrenado para ejecutarlo en el navegador."""

import hashlib
import json
from pathlib import Path

import onnx
from ultralytics import YOLO


if __name__ == "__main__":
    carpeta = Path(__file__).resolve().parent / "space"
    config = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
    modelos = json.loads((carpeta / "modelos.json").read_text(encoding="utf-8"))
    for modelo in modelos.values():
        pesos = carpeta / modelo["pesos"]
        # Comprobamos que exportamos exactamente los pesos que evaluamos.
        if hashlib.sha256(pesos.read_bytes()).hexdigest() != modelo["sha256"]:
            raise ValueError(f"La huella de {pesos.name} difiere de modelos.json.")
        if "verificador" in modelo and hashlib.sha256((carpeta / modelo["verificador"]).read_bytes()).hexdigest() != modelo["sha256_verificador"]:
            raise ValueError("El verificador difiere del evaluado con YOLO11n.")
        # Conservamos el umbral mínimo del selector e incluimos la supresión de cajas repetidas.
        archivo = YOLO(str(pesos)).export(format="onnx", imgsz=config["lado_modelo"], batch=1,
                                          opset=17, simplify=False, dynamic=False, nms=True,
                                          conf=0.05, iou=config["iou_nms"], max_det=300, device="cpu")
        onnx.checker.check_model(archivo)
        print(f"Guardamos y validamos {Path(archivo).name}.")
