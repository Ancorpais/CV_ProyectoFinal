"""Comparamos YOLO11s con y sin una segunda lectura de las cajas mediante CLIP."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

from evaluacion import CLASES, contar, emparejar, inferir_particion, puntuaciones
from space.clip_detecciones import CapaCLIP


RAIZ = Path(__file__).resolve().parent
SALIDA = RAIZ / "resultados/clip_yolo11s"
BASE = "YOLO11s publicado"
AMPLIO = "YOLO11s a 0,05"
CONTROL = "YOLO11s ajustado"
FUSION = "YOLO11s + CLIP"


def cargar_detector():
    datos = json.loads((RAIZ / "space/modelos.json").read_text(encoding="utf-8"))["principal"]
    pesos = RAIZ / "space" / datos["pesos"]
    if hashlib.sha256(pesos.read_bytes()).hexdigest() != datos["sha256"]:
        raise ValueError("Los pesos de YOLO11s difieren de los publicados.")
    return YOLO(str(pesos))


def comparar_foto(foto, detector, clip, umbrales):
    """Devolvemos las cajas del detector publicado y las de la segunda lectura de CLIP."""
    from space.app import a_rgb, configuracion

    entrada = a_rgb(foto)
    config = configuracion()
    entrada.thumbnail((config["lado_preparado"],) * 2, Image.Resampling.LANCZOS)
    resultado = detector.predict(entrada, imgsz=512, conf=0.05, iou=0.70, max_det=300,
                                 rect=False, device=clip.dispositivo, verbose=False)[0]
    cajas = resultado.boxes.cpu()
    candidatas = list(zip(cajas.cls.int().tolist(), cajas.conf.tolist(), *cajas.xyxyn.numpy().T.tolist()))
    revisadas = clip.puntuar(entrada, candidatas)
    return {BASE: [c for c in candidatas if c[1] >= 0.10],
            FUSION: [c for c in revisadas if c[1] >= umbrales[c[0]]]}


def leer_cajas(ruta):
    cajas = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            clase, *coordenadas = linea.split()
            cajas.append([int(clase), *map(float, coordenadas)])
    return cajas


def medir_particion(carpeta, tabla, detector, clip):
    tabla = tabla.copy()
    tabla["cajas"] = [leer_cajas(carpeta / "labels" / f"{clave}.txt") for clave in tabla.id]
    con_yolo = inferir_particion(detector, carpeta / "images", tabla, 512, clip.dispositivo)
    con_clip = {}
    for foto in tabla.itertuples():
        propuestas = [(c, p, *xy) for c, p, _, *xy in con_yolo[foto.id]]
        with Image.open(carpeta / "images" / f"{foto.id}.jpg") as imagen:
            revisadas = clip.puntuar(imagen.convert("RGB"), propuestas)
        # Rehacemos las parejas por confianza final para que una caja duplicada no sume dos aciertos.
        con_clip[foto.id] = emparejar(foto.cajas, revisadas, iou=0.50)
    return con_yolo, con_clip


def ajustar_umbrales(predicciones, tabla, objetivos):
    # Elegimos por clase el mejor F1 que conserve los aciertos del detector publicado en validación.
    filas = [(clase, valor, acierto) for cajas in predicciones.values() for clase, valor, acierto, *_ in cajas]
    propuestas = pd.DataFrame(filas, columns=["clase", "valor", "acierto"])
    cortes = []
    for indice, clase in enumerate(CLASES):
        serie = propuestas.loc[propuestas.clase.eq(indice)].groupby("valor").acierto
        curva = serie.agg(["sum", "count"]).sort_index(ascending=False).cumsum()
        curva["F1"] = 2 * curva["sum"] / (int(tabla[clase].sum()) + curva["count"])
        validos = curva.loc[curva["sum"] >= objetivos.loc[clase, "VP"]]
        if validos.empty:
            raise ValueError(f"No alcanzamos el objetivo de sensibilidad para {clase} en validación.")
        cortes.append(float(validos["F1"].idxmax()))
    return cortes


def medir(tabla, predicciones, umbrales):
    retenidas = {clave: [p for p in cajas if p[1] >= umbrales[p[0]]] for clave, cajas in predicciones.items()}
    return contar(tabla, retenidas, 0)


def intervalos_test(por_metodo):
    # Remuestreamos grupos completos y mantenemos juntos los aciertos y errores de ambos métodos.
    filas = []
    for clase in (*CLASES, "total micro"):
        def grupos(metodo):
            detalle = por_metodo[metodo]
            if clase != "total micro":
                detalle = detalle.loc[detalle.Clase.eq(clase)]
            return detalle.groupby("grupo", sort=True)[["VP", "FP", "FN"]].sum()

        principal = grupos(FUSION)
        azar = np.random.default_rng(42)
        indices = azar.integers(len(principal), size=(5000, len(principal)))
        def tasas(tabla):
            vp, fp, fn = tabla.to_numpy()[indices].sum(axis=1).T
            return np.array([vp / (vp + fp).clip(1), vp / (vp + fn).clip(1)])

        for referencia in (BASE, CONTROL):
            otra = grupos(referencia).reindex(principal.index)
            diferencias = tasas(principal) - tasas(otra)
            for nombre, delta in zip(("Precisión", "Sensibilidad"), diferencias, strict=True):
                inferior, superior = np.quantile(delta, [0.025, 0.975])
                filas.append([referencia, clase, nombre, inferior, superior])
    return pd.DataFrame(filas, columns=["Referencia", "Clase", "Métrica", "Inferior", "Superior"])


def evaluar(experimento, destino):
    detector = cargar_detector()
    clip = CapaCLIP("cuda" if torch.cuda.is_available() else "cpu")
    muestra = pd.read_csv(experimento / "resultados/particiones.csv")
    entrega = pd.read_csv(RAIZ / "resultados/particiones.csv")
    columnas = ["id", "parte", "grupo", "fuego", "humo"]
    pd.testing.assert_frame_equal(muestra[columnas].sort_values("id").reset_index(drop=True),
                                  entrega[columnas].sort_values("id").reset_index(drop=True))
    assert muestra.id.is_unique and muestra.groupby("grupo").parte.nunique().max() == 1
    cortes = {BASE: [0.10, 0.10], AMPLIO: [0.05, 0.05]}
    tablas = []
    for parte in ("val", "test"):
        tabla = muestra.loc[muestra.parte.eq(parte)]
        yolo, fusion = medir_particion(experimento / "dataset" / parte, tabla, detector, clip)
        if parte == "val":
            objetivos = puntuaciones(medir(tabla, yolo, cortes[BASE]))
            cortes[CONTROL] = ajustar_umbrales(yolo, tabla, objetivos)
            cortes[FUSION] = ajustar_umbrales(fusion, tabla, objetivos)
        cuentas = {}
        for metodo, corte in cortes.items():
            cuentas[metodo] = medir(tabla, fusion if metodo == FUSION else yolo, corte)
            resumen = puntuaciones(cuentas[metodo]).reset_index()
            tablas.append(resumen.assign(Partición=parte, Método=metodo, Fotos=len(tabla)))
        print(f"Completamos {parte} con {len(tabla)} fotos.", flush=True)

    metricas = pd.concat(tablas, ignore_index=True)
    publicado = pd.read_csv(RAIZ / "resultados/reevaluacion_2026-12-10/comparacion_detectores.csv")
    campos = ["VP", "FP", "FN"]
    original = publicado[publicado.Detector.str.startswith("YOLO11s")].set_index("Clase")
    actual = puntuaciones(cuentas[BASE]).reindex(original.index)
    pd.testing.assert_frame_equal(actual[campos], original[campos])
    destino.mkdir(parents=True, exist_ok=True)
    metricas.to_csv(destino / "metricas.csv", index=False)
    pd.DataFrame.from_dict(cortes, orient="index", columns=CLASES).to_csv(destino / "umbrales.csv", index_label="Método")
    intervalos_test(cuentas).to_csv(destino / "intervalos_test.csv", index=False)
    print(metricas.loc[metricas["Partición"].eq("test"), ["Método", "Clase", *campos, "Precisión", "Sensibilidad", "F1"]].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experimento", type=Path, help="Carpeta con dataset/ y resultados/particiones.csv")
    parser.add_argument("--salida", type=Path, default=SALIDA)
    opciones = parser.parse_args()
    evaluar(opciones.experimento, opciones.salida)
