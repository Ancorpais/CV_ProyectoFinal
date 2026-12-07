"""Conjunto externo de falsas alarmas reales (Pyro-SDIS v2.0) para medir cómo distinguimos humo de nubes y niebla.

Pyro-SDIS v2.0 (Pyronear, Apache 2.0) añade 1.634 imágenes sin humo que eran falsas alarmas del sistema de
Pyronear en cámaras forestales: nubes, niebla, neblina, gotas o piezas de la propia cámara. Las usamos como
negativos difíciles junto con imágenes de humo. Descartamos todo lo que esté en nuestra colección y las imágenes
de humo de una cámara y día que ya usamos, para que la medida no se contamine con escenas de entrenamiento.
"""

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPOSITORIO = "pyronear/pyro-sdis"
VERSION = "v2.0"
FICHEROS = ["val-00000-of-00001", "train-00000-of-00003", "train-00001-of-00003", "train-00002-of-00003"]
MAX_HUMO = 900          # imágenes de humo en la muestra (como mucho 6 por cámara y día)
CONF_MINIMA = 0.01      # guardamos casi todas las cajas de YOLO para poder recorrer umbrales
CONF_CAJAS = 0.05       # cajas de humo que pasan al verificador


def tallo(ruta):
    nombre = ruta.split("/")[-1]
    return re.sub(r"_jpg\.rf\.[0-9a-f]+\.jpg$", "", nombre).replace(".jpg", "")


def camara_y_dia(nombre):
    m = re.match(r"(.+?)_(\d{4}-\d{2}-\d{2})T", nombre)
    return (m.group(1), m.group(2)) if m else None


def construir(carpeta, auditoria, semilla=42):
    """Descargamos Pyro-SDIS v2.0, filtramos y guardamos imágenes y manifiesto en carpeta."""
    from huggingface_hub import HfApi, hf_hub_download

    carpeta = Path(carpeta)
    manifiesto = carpeta / "manifiesto.csv"
    if manifiesto.exists():
        return pd.read_csv(manifiesto)
    (carpeta / "img").mkdir(parents=True, exist_ok=True)
    revision = next(t.target_commit for t in HfApi().list_repo_refs(REPOSITORIO, repo_type="dataset").tags if t.name == VERSION)
    nuestras = {tallo(r) for r in auditoria.ruta}
    dias_nuestros = {camara_y_dia(t) for t in nuestras}
    filas = []
    for fichero in FICHEROS:
        ruta = hf_hub_download(REPOSITORIO, f"data/{fichero}.parquet", repo_type="dataset", revision=revision)
        tabla = pd.read_parquet(ruta)
        tabla["tallo"] = tabla.image_name.str.replace(".jpg", "", regex=False)
        tabla["humo"] = tabla.annotations.str.strip().ne("")
        tabla = tabla[~tabla.tallo.isin(nuestras) & ~tabla.tallo.map(camara_y_dia).isin(dias_nuestros)]
        for fila in tabla.itertuples():
            filas.append({"tallo": fila.tallo, "humo": fila.humo, "annotations": fila.annotations,
                          "partner": fila.partner, "camera": fila.camera, "date": fila.date,
                          "split_pyro": fichero.split("-")[0], "bytes": fila.image["bytes"]})
    todas = pd.DataFrame(filas)
    todas["dia"] = todas.tallo.map(camara_y_dia)
    humo = (todas[todas.humo].groupby("dia", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), 6), random_state=semilla)))
    humo = humo.sample(min(MAX_HUMO, len(humo)), random_state=semilla)
    muestra = pd.concat([todas[~todas.humo], humo])
    for fila in muestra.itertuples():
        (carpeta / "img" / f"{fila.tallo}.jpg").write_bytes(fila.bytes)
    muestra = muestra.drop(columns=["bytes", "dia"])
    muestra["revision"] = revision
    muestra.to_csv(manifiesto, index=False)
    return muestra


def repartir_por_camara(muestra, semilla=42):
    """Mitad de las cámaras para ajustar (A) y la otra mitad para medir (B)."""
    camaras = np.array(sorted(muestra.camera.unique()))
    np.random.default_rng(semilla).shuffle(camaras)
    ajuste = set(camaras[: len(camaras) // 2])
    return np.where(muestra.camera.isin(ajuste), "A · ajuste", "B · prueba")


def predecir(muestra, carpeta, nombre, preprocesar=None):
    """Cajas de YOLO (todas las clases, confianza ≥ 0,01) con el mismo flujo que la demo; guardamos caché."""
    from space.app import a_rgb, inferir

    cache = Path(carpeta) / f"pred_{nombre}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    salida = {}
    for fila in muestra.itertuples():
        with Image.open(Path(carpeta) / "img" / f"{fila.tallo}.jpg") as imagen:
            foto = a_rgb(imagen)
        foto.thumbnail((640, 640), Image.Resampling.LANCZOS)
        if preprocesar is not None:
            foto = preprocesar(foto)
        salida[fila.tallo] = [list(map(float, c)) for c in inferir(foto, CONF_MINIMA)]
    cache.write_text(json.dumps(salida))
    return salida


def quitar_neblina(foto, omega=0.85, radio=7, t_min=0.2):
    """Prior del canal oscuro (He et al., 2009): estimamos la luz atmosférica y la transmisión y la invertimos."""
    from space.verificacion import _minimo_local

    rgb = np.asarray(foto, dtype=float) / 255
    oscuro = _minimo_local(rgb.min(axis=2), radio)
    n = max(1, int(oscuro.size * 0.001))
    luz = rgb.reshape(-1, 3)[np.argsort(oscuro.ravel())[-n:]].max(axis=0)
    transmision = 1 - omega * _minimo_local((rgb / luz).min(axis=2), radio)
    limpia = (rgb - luz) / np.clip(transmision, t_min, 1)[..., None] + luz
    return Image.fromarray((np.clip(limpia, 0, 1) * 255).astype(np.uint8))


def iou(a, b):
    ancho = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    alto = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    interseccion = ancho * alto
    return interseccion / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - interseccion, 1e-9)


def medir_cajas(muestra, carpeta, predicciones):
    """Medidas clásicas y de CLIP para cada caja de humo con confianza ≥ 0,05; guardamos caché."""
    from space import verificacion as V
    from space.app import a_rgb

    cache = Path(carpeta) / "medidas_cajas.csv"
    if cache.exists():
        return pd.read_csv(cache)
    filas = []
    for fila in muestra.itertuples():
        cajas = [c for c in predicciones[fila.tallo] if int(c[0]) == 1 and c[1] >= CONF_CAJAS]
        if not cajas:
            continue
        with Image.open(Path(carpeta) / "img" / f"{fila.tallo}.jpg") as imagen:
            foto = a_rgb(imagen)
        mapas = V.preparar(foto)
        referencias = []
        if fila.humo:
            for linea in fila.annotations.strip().splitlines():
                _, x, y, w, h = map(float, linea.split())
                referencias.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        clip = V.clip_recortes(foto, [c[2:] for c in cajas])
        for caja, probabilidades in zip(cajas, clip):
            medidas = V.medidas(mapas, caja[2:], caja[1])
            medidas.update(probabilidades)
            medidas.update(tallo=fila.tallo, camera=fila.camera, imagen_humo=fila.humo,
                           es_humo=float(max((iou(caja[2:], r) for r in referencias), default=0) >= 0.3))
            filas.append(medidas)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(cache, index=False)
    return tabla


def puntuacion_por_imagen(muestra, cajas, columna):
    """Puntuación de cada imagen: la mayor de sus cajas de humo (0 si no hay ninguna)."""
    return cajas.groupby("tallo")[columna].max().reindex(muestra.tallo).fillna(0).to_numpy()


def falsas_alarmas_con_avisos(puntuacion, humo, avisos):
    """Falsas alarmas en imágenes sin humo cuando avisamos en esa fracción de imágenes con humo."""
    positivas = np.sort(puntuacion[humo])[::-1]
    umbral = positivas[int(np.ceil(avisos * len(positivas))) - 1]
    return float((puntuacion[~humo] >= umbral).mean())
