"""Recalculamos las ocho casillas de la matriz de YOLO11s para cada foto de prueba."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from evaluacion import CLASES, esquinas, inferir_particion, solapamiento


def matriz_por_foto(anotaciones, predicciones, confianza=0.10, iou_minima=0.50):
    cajas_reales = esquinas(anotaciones)
    clases_reales = np.array([caja[0] for caja in anotaciones], dtype=int)
    libres = np.ones(len(anotaciones), dtype=bool)
    pendientes = sorted((p for p in predicciones if p[1] >= confianza), key=lambda p: -p[1])
    matriz = np.zeros((3, 3), dtype=int)

    # Emparejamos primero los aciertos y después buscamos cambios de clase entre las cajas restantes.
    for misma_clase in (True, False):
        sin_pareja = []
        for propuesta in pendientes:
            clase, _, _, *coordenadas = propuesta
            indices = np.flatnonzero(libres & (clases_reales == clase)) if misma_clase else np.flatnonzero(libres)
            if indices.size:
                ious = solapamiento(np.array(coordenadas), cajas_reales[indices])
                posicion = int(ious.argmax())
                if ious[posicion] >= iou_minima:
                    mejor = indices[posicion]
                    matriz[clases_reales[mejor], clase] += 1
                    libres[mejor] = False
                    continue
            sin_pareja.append(propuesta)
        pendientes = sin_pareja

    # Contamos por separado los objetos omitidos y las predicciones que quedan sin referencia.
    for clase in clases_reales[libres]:
        matriz[clase, 2] += 1
    for clase, *_ in pendientes:
        matriz[2, clase] += 1
    return matriz


def leer_anotaciones(archivo):
    cajas = []
    for linea in archivo.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            clase, *coordenadas = linea.split()
            cajas.append([int(clase), *map(float, coordenadas)])
    return cajas


def evaluar(experimento, destino):
    # Recuperamos los pesos publicados y las mismas imágenes y etiquetas que usamos en la reevaluación.
    principal = json.loads((RAIZ / "space/modelos.json").read_text(encoding="utf-8"))["principal"]
    pesos = RAIZ / "space" / principal["pesos"]
    if hashlib.sha256(pesos.read_bytes()).hexdigest() != principal["sha256"]:
        raise ValueError("La huella del detector difiere de la publicada.")
    test = pd.read_csv(experimento / "resultados/particiones.csv").query("parte == 'test'").copy()
    carpeta = experimento / "dataset/test"
    test["cajas"] = [leer_anotaciones(carpeta / "labels" / f"{clave}.txt") for clave in test.id]
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    predicciones = inferir_particion(YOLO(str(pesos)), carpeta / "images", test, 512, dispositivo)

    # Guardamos ocho recuentos por foto e incluimos las fotos sin objetos ni predicciones.
    filas = []
    for foto in test.itertuples():
        matriz = matriz_por_foto(foto.cajas, predicciones[foto.id])
        filas.append([foto.id, *matriz.ravel()[:-1]])
    columnas = [f"{real}/{pred}" for real in (*CLASES, "sin objeto")
                for pred in (*CLASES, "sin detección") if (real, pred) != ("sin objeto", "sin detección")]
    pd.DataFrame(filas, columns=["id", *columnas]).to_csv(destino, index=False)


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("experimento", type=Path, help="Carpeta con dataset/test y resultados/particiones.csv")
    argumentos.add_argument("destino", type=Path, help="CSV que recibirá los recuentos por fotografía")
    opciones = argumentos.parse_args()
    LOGGER.setLevel(40)
    evaluar(opciones.experimento, opciones.destino)
