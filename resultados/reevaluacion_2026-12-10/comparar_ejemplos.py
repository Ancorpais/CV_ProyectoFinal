import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils import LOGGER

# Localizamos la aplicación en la raíz al ejecutar este archivo directamente.
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from space import app


def comparar(raiz, salida):
    # Usamos las dos fotos de la demo para poder repetir la comparación con los mismos ejemplos.
    config = app.configuracion()
    pesos = salida / "yolo11s_512.pt"
    if not pesos.is_file():
        pesos = raiz / "space/yolo11s_512.pt"
    modelos = {"YOLO11n de la entrega": app.cargar_modelo(), "YOLO11s a 512": YOLO(str(pesos))}
    figura, ejes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
    filas = []
    for i, ejemplo in enumerate(config["ejemplos"]):
        with Image.open(raiz / "space" / ejemplo["archivo"]) as entrada:
            foto = app.a_rgb(entrada)
        ejes[i, 0].imshow(foto)
        ejes[i, 0].set_title(f"Foto {i + 1} · Original", fontsize=12)
        reducida = foto.copy()
        reducida.thumbnail((config["lado_preparado"],) * 2, Image.Resampling.LANCZOS)
        for j, (nombre, modelo) in enumerate(modelos.items(), start=1):
            # Mantenemos el pretratamiento, el umbral y la inferencia de la página al cambiar de detector.
            with patch.object(app, "cargar_modelo", return_value=modelo):
                cajas = app.inferir(reducida, config["confianza"])
            marcada, tabla = app.marcar(foto, cajas)
            ejes[i, j].imshow(marcada)
            conteo = {clase: sum(fila[0] == clase for fila in tabla) for clase in app.CLASES}
            ejes[i, j].set_title(f"{nombre}\n{conteo['fuego']} de fuego · {conteo['humo']} de humo", fontsize=11)
            filas.append({"Foto": ejemplo["archivo"], "Detector": nombre, **conteo, "Confianza": config["confianza"]})
    for eje in ejes.flat:
        eje.axis("off")
    figura.savefig(salida / "ejemplos.png", dpi=140, facecolor="white", bbox_inches="tight")
    plt.close(figura)
    pd.DataFrame(filas).to_csv(salida / "ejemplos.csv", index=False)


if __name__ == "__main__":
    LOGGER.setLevel(40)
    salida = Path(__file__).resolve().parent
    comparar(RAIZ, salida)
