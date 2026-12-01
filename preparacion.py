"""Preparamos imágenes y anotaciones YOLO y separamos las escenas por grupos."""

import hashlib
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError
from scipy.optimize import linear_sum_assignment


PARTICIONES = ("train", "valid", "test")
EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def inventariar(raiz):
    fichas = defaultdict(list)
    resumen = []
    for parte in PARTICIONES:
        imagenes = sorted(p for p in (raiz / parte / "images").iterdir() if p.suffix.lower() in EXTENSIONES)
        etiquetas = {p.stem for p in (raiz / parte / "labels").glob("*.txt")}
        nombres = {p.stem for p in imagenes}
        for imagen in imagenes:
            fichas[imagen.name.lower()].append(imagen.relative_to(raiz).as_posix())
        resumen.append((parte, len(imagenes), len(etiquetas), len(nombres - etiquetas), len(etiquetas - nombres)))
    columnas = ["Origen", "Imágenes", "Etiquetas", "Sin etiqueta", "Etiquetas huérfanas"]
    return fichas, pd.DataFrame(resumen, columns=columnas).set_index("Origen")


def leer_cajas(texto):
    cajas = set()
    repetidas = 0
    for linea in texto.splitlines():
        if not linea.strip():
            continue
        campos = linea.split()
        if len(campos) != 5 or campos[0] not in {"0", "1"}:
            raise ValueError("formato o clase incorrectos")
        try:
            x, y, w, h = map(float, campos[1:])
        except ValueError as exc:
            raise ValueError("coordenadas ilegibles") from exc
        bordes = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        if not np.isfinite(bordes).all() or w <= 0 or h <= 0:
            raise ValueError("caja degenerada o no finita")
        # Toleramos únicamente el redondeo de la última cifra de un borde.
        if bordes.min() < -0.00001 or bordes.max() > 1.00001:
            raise ValueError("caja fuera de imagen")
        x1, y1, x2, y2 = bordes.clip(0, 1)
        caja = (int(campos[0]), *np.round([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 8))
        if caja[3] <= 0 or caja[4] <= 0:
            raise ValueError("caja degenerada o no finita")
        repetidas += int(caja in cajas)
        cajas.add(caja)
    return tuple(sorted(cajas)), repetidas


def anotaciones_equivalentes(primera, segunda):
    if primera == segunda:
        return True
    if len(primera) != len(segunda):
        return False
    a, b = np.asarray(primera), np.asarray(segunda)
    def bordes(cajas):
        return np.column_stack((cajas[:, 1:3] - cajas[:, 3:5]/2, cajas[:, 1:3] + cajas[:, 3:5]/2))
    izquierda, derecha = bordes(a)[:, None, :], bordes(b)[None, :, :]
    delta = np.abs(izquierda - derecha).max(axis=2)
    lados = np.minimum(izquierda[:, :, 2:], derecha[:, :, 2:]) - np.maximum(izquierda[:, :, :2], derecha[:, :, :2])
    interseccion = np.maximum(lados, 0).prod(axis=2)
    union = (a[:, 3]*a[:, 4])[:, None] + (b[:, 3]*b[:, 4])[None, :] - interseccion
    compatibles = (a[:, 0, None] == b[:, 0]) & (delta <= 2/608) & (interseccion/union >= 0.75)
    # Exigimos una correspondencia uno a uno incluso si cambia el orden de las líneas.
    filas, columnas = linear_sum_assignment(~compatibles)
    return bool(compatibles[filas, columnas].all())


def auditar_archivo(raiz, rutas):
    fila = dict(ruta=rutas[0], copias=len(rutas), test_original=any(p.startswith("test/") for p in rutas))
    huellas, anotaciones = set(), []
    try:
        for ruta in rutas:
            imagen = raiz / ruta
            contenido = imagen.read_bytes()
            huellas.add(hashlib.sha256(contenido).hexdigest())
            etiqueta = imagen.parent.parent / "labels" / (imagen.stem + ".txt")
            if not etiqueta.is_file():
                raise ValueError("sin etiqueta")
            cajas, repetidas = leer_cajas(etiqueta.read_text(encoding="utf-8-sig"))
            anotaciones.append(cajas)
        if len(huellas) != 1:
            raise ValueError("copias con imágenes distintas")
        cajas = anotaciones[0]
        if not all(anotaciones_equivalentes(cajas, otras) for otras in anotaciones[1:]):
            raise ValueError("copias con anotaciones incompatibles")
        with Image.open(BytesIO(contenido)) as foto:
            foto.load()
            if foto.getexif().get(274, 1) != 1:
                raise ValueError("orientación EXIF ambigua")
            if min(foto.size) < 8:
                raise ValueError("resolución insuficiente")
            ancho, alto = foto.size
        fila.update(estado="válida", sha256=huellas.pop(), cajas=cajas, ancho=ancho, alto=alto,
                    fuego=sum(c[0] == 0 for c in cajas), humo=sum(c[0] == 1 for c in cajas),
                    filas_repetidas=repetidas, conciliada=any(cajas != otras for otras in anotaciones[1:]))
    except (OSError, UnidentifiedImageError, UnicodeError, ValueError) as error:
        fila["estado"] = str(error) if isinstance(error, ValueError) and not isinstance(error, UnicodeError) else "archivo ilegible"
    return fila


def auditar(raiz, fichas):
    # Decodificamos una imagen completa por nombre y comparamos sus copias mediante SHA-256.
    with ThreadPoolExecutor(max_workers=8) as equipo:
        filas = equipo.map(lambda rutas: auditar_archivo(raiz, rutas), fichas.values())
        return pd.DataFrame(filas)


def identificar(ruta):
    nombre = Path(ruta).stem.lower().split(".rf.")[0]
    base = re.sub(r"([._-](?:jpg|jpeg|png))+$", "", nombre).strip("-_")
    camara = re.match(r"((?:sdis|force)-\d+_[\w-]+?)-\d+_(\d{4}-\d\d-\d\d)t", base)
    video = re.match(r"(.+?)[_.-](?:mp4|avi|mov)[_-]\d+", base)
    if camara:
        sitio, fecha = camara.groups()
        return base, "cámara/" + sitio, "cámara", sitio + "/" + fecha
    if video or re.fullmatch(r"frame[_-]\d+", base):
        serie = video.group(1) if video else "frame_local"
        return base, "vídeo/" + serie, "vídeo", serie
    if ".rf." not in Path(ruta).name.lower() and base.startswith(("imagen", "_imagen", "incendioforestal", "falso")):
        return base, "serie/fotos_locales", "serie local", "fotos_locales"
    return base, "foto/" + base, "fotografía", base


def seleccionar(auditoria, por_dia=3, por_video=16):
    datos = auditoria.loc[auditoria.estado.eq("válida")].sort_values("ruta").copy()
    pasos = {"Nombres con imagen y etiqueta válidas": len(datos)}
    # Comparamos también las etiquetas de archivos idénticos que tienen nombres diferentes.
    repetidos = datos[datos.sha256.duplicated(keep=False)]
    incompatibles = {huella for huella, grupo in repetidos.groupby("sha256")
                     if not all(anotaciones_equivalentes(grupo.cajas.iloc[0], c) for c in grupo.cajas)}
    conflicto = datos.sha256.isin(incompatibles)
    pasos["Nombres con etiquetas contradictorias para los mismos bytes"] = int(conflicto.sum())
    datos = datos[~conflicto].copy()
    datos["test_original"] = datos.groupby("sha256").test_original.transform("max")
    datos = datos.drop_duplicates("sha256").copy()
    pasos["Imágenes con SHA-256 único y anotación coherente"] = len(datos)
    columnas = ["base", "familia", "tipo", "serie"]
    datos[columnas] = pd.DataFrame(datos.ruta.map(identificar).tolist(), index=datos.index)
    datos["test_original"] = datos.groupby("base").test_original.transform("max")
    datos = datos.drop_duplicates("base").copy()
    pasos["Originales tras reunir variantes de un nombre"] = len(datos)
    datos["perfil"] = np.select(
        [datos.fuego.gt(0) & datos.humo.gt(0), datos.fuego.gt(0), datos.humo.gt(0)],
        ["ambas", "fuego", "humo"], default="fondo")
    datos["test_original"] = datos.groupby("familia").test_original.transform("max")
    indices = []
    for (tipo, _, _), serie in datos.groupby(["tipo", "serie", "perfil"], sort=True):
        # Distribuimos la muestra a lo largo del tiempo y conservamos los fondos confirmados.
        orden = serie.base.str.replace(r"\d+", lambda m: m.group().zfill(12), regex=True)
        serie = serie.loc[orden.sort_values().index]
        limite = {"cámara": por_dia, "vídeo": por_video, "serie local": por_video}.get(tipo, len(serie))
        posiciones = np.linspace(0, len(serie) - 1, min(limite, len(serie)), dtype=int)
        indices.extend(serie.index[posiciones])
    seleccion = datos.loc[indices].sort_values("ruta").reset_index(drop=True)
    pasos["Imágenes tras espaciar las secuencias"] = len(seleccion)
    return seleccion, pd.Series(pasos, name="Nombres o imágenes")


def huella_visual(ruta):
    with Image.open(ruta) as imagen:
        gris = imagen.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    frecuencias = cv2.dct(np.asarray(gris, dtype=np.float32))[:8, :8].ravel()
    bits = frecuencias > np.median(frecuencias[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def agrupar_escenas(datos, raiz, distancia=4):
    familias = datos.familia.tolist()
    padre = {familia: familia for familia in familias}

    def representante(familia):
        while padre[familia] != familia:
            padre[familia] = padre[padre[familia]]
            familia = padre[familia]
        return familia

    with ThreadPoolExecutor(max_workers=8) as equipo:
        huellas = list(equipo.map(lambda ruta: huella_visual(raiz / ruta), datos.ruta))
    for i, actual in enumerate(huellas):
        for j in range(i):
            if familias[i] != familias[j] and (actual ^ huellas[j]).bit_count() <= distancia:
                padre[representante(familias[i])] = representante(familias[j])
    return [representante(familia) for familia in familias]


def repartir(datos, semilla, proporciones=(0.70, 0.15, 0.15)):
    rasgos = pd.DataFrame({
        "grupo": datos.grupo, "imágenes": 1, "con fuego": datos.fuego.gt(0).astype(int),
        "con humo": datos.humo.gt(0).astype(int), "fondos": datos.perfil.eq("fondo").astype(int),
        "cajas de fuego": datos.fuego, "cajas de humo": datos.humo,
        "de cámara": datos.tipo.eq("cámara").astype(int),
    }).groupby("grupo").sum()
    valores = rasgos.to_numpy(dtype=float)
    fijados = datos.groupby("grupo").test_original.any().reindex(rasgos.index).to_numpy()
    objetivo = np.asarray(proporciones)[:, None]
    azar = np.random.default_rng(semilla)
    mejor_error = np.inf
    for _ in range(1500):
        destinos = azar.choice(3, size=len(rasgos), p=proporciones)
        destinos[fijados] = 2
        totales = np.stack([valores[destinos == i].sum(axis=0) for i in range(3)])
        if (totales[:, 1:4] == 0).any():
            continue
        error = np.mean(np.abs(totales / np.maximum(valores.sum(axis=0), 1) - objetivo) / objetivo)
        if error < mejor_error:
            mejor_error = error
            elegidos = destinos.copy()
    if not np.isfinite(mejor_error):
        raise ValueError("Faltan grupos para representar las clases y el fondo en las tres particiones.")
    asignacion = dict(zip(rasgos.index, np.array(["train", "val", "test"])[elegidos]))
    return datos.grupo.map(asignacion)


def materializar(datos, raiz, destino, lado=640):
    for parte in ("train", "val", "test"):
        for sub in ("images", "labels"):
            (destino / parte / sub).mkdir(parents=True, exist_ok=True)
    for fila in datos.itertuples():
        original = raiz / fila.ruta
        salida = destino / fila.parte / "images" / (fila.id + ".jpg")
        with Image.open(original) as foto:
            if foto.format == "JPEG" and foto.mode == "RGB" and max(foto.size) <= lado:
                shutil.copyfile(original, salida)
            else:
                # Conservamos el encuadre y las coordenadas relativas al reducir el lado largo.
                rgb = foto.convert("RGB")
                rgb.thumbnail((lado, lado), Image.Resampling.LANCZOS)
                rgb.save(salida, quality=95)
        texto = "".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c, x, y, w, h in fila.cajas)
        (destino / fila.parte / "labels" / (fila.id + ".txt")).write_text(texto, encoding="utf-8")
    declaracion = {"path": destino.resolve().as_posix(), "train": "train/images", "val": "val/images",
                   "test": "test/images", "names": {0: "fuego", 1: "humo"}}
    archivo = destino / "data.yaml"
    archivo.write_text(yaml.safe_dump(declaracion, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return archivo
