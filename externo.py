"""Evaluacion externa de humo con Pyro-SDIS v2.0 y negativos dificiles.

Conservamos el protocolo historico (candidatos desde 0.05, IoU 0.30 y
particion por camaras), no el supuesto de independencia respecto a YOLO.
Los resultados de una nueva muestra o modelo deben evaluarse de nuevo.
"""

import hashlib
import io
import json
import math
import re
import shutil
import tempfile
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPOSITORIO = "pyronear/pyro-sdis"
VERSION = "v2.0"
FICHEROS = ["val-00000-of-00001", "train-00000-of-00003", "train-00001-of-00003", "train-00002-of-00003"]
MAX_HUMO = 900
MAX_POR_DIA = 6
CONF_MINIMA = 0.01
CONF_CAJAS = 0.05
IOU_HUMO = 0.30
CLASE_PYRO = 0
CLASE_YOLO = 1
TOL_COORD = 1e-5
ESQUEMA_CACHE = 2
COLUMNAS_MANIFIESTO = ["tallo", "humo", "annotations", "partner", "camera", "date", "split_pyro", "sha256", "revision"]


def _huella(datos):
    return hashlib.sha256(datos).hexdigest()


def _hash_archivo(ruta):
    with Path(ruta).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _json(datos):
    return json.dumps(datos, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _hash_json(datos):
    return _huella(_json(datos).encode("utf-8"))


def _escribir(ruta, contenido):
    """Publicacion de un archivo completo, en el mismo sistema de archivos."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ruta.parent, delete=False) as f:
        temporal = Path(f.name)
        try:
            f.write(contenido)
        except BaseException:
            f.close()
            temporal.unlink(missing_ok=True)
            raise
    try:
        temporal.replace(ruta)
    finally:
        temporal.unlink(missing_ok=True)


def _leer_json(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def _guardar_cache(ruta, datos, clave):
    _escribir(ruta, datos)
    _escribir(ruta.with_suffix(ruta.suffix + ".meta.json"), _json({"clave": clave, "sha256": _huella(datos)}).encode("utf-8"))


def _leer_cache(ruta, clave):
    meta = ruta.with_suffix(ruta.suffix + ".meta.json")
    if not ruta.is_file() or not meta.is_file():
        return None
    try:
        marca = _leer_json(meta)
        if marca["clave"] != clave:
            return None
        datos = ruta.read_bytes()
        return datos if _huella(datos) == marca["sha256"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _versiones(*paquetes):
    resultado = {}
    for p in paquetes:
        try:
            resultado[p] = version(p)
        except PackageNotFoundError:
            resultado[p] = None
    return resultado


def tallo(ruta):
    """Nombre original sin extension de imagen ni sufijo de Roboflow."""
    nombre = str(ruta).replace("\\", "/").rsplit("/", 1)[-1]
    nombre = re.sub(r"_jpe?g\.rf\.[0-9a-f]+\.jpe?g$", "", nombre, flags=re.I)
    return re.sub(r"\.jpe?g$", "", nombre, flags=re.I)


def camara_y_dia(nombre):
    m = re.match(r"(.+?)_(\d{4}-\d{2}-\d{2})[Tt]", nombre)
    if not m:
        return None
    try:
        date.fromisoformat(m.group(2))
    except ValueError:
        return None
    return m.group(1), m.group(2)


def _tallo_seguro(nombre):
    if not isinstance(nombre, str) or not re.fullmatch(r"[\w.-]+", nombre) or nombre in {".", ".."}:
        raise ValueError(f"Identificador de imagen no valido: {nombre!r}")
    return nombre


def _bool(valor):
    if isinstance(valor, (bool, np.bool_)):
        return bool(valor)
    if isinstance(valor, (str, int, np.integer)):
        s = str(valor).strip().lower()
        if s in {"true", "1", "false", "0"}:
            return s in {"true", "1"}
    raise ValueError(f"Etiqueta booleana no valida: {valor!r}")


def _referencias(anotaciones):
    """Pyro v2.0: clase 0, formato YOLO xywh normalizado. Vacio = sin humo."""
    if not isinstance(anotaciones, str):
        raise ValueError("Anotaciones ausentes: no se interpretan como fondo.")
    cajas = []
    for linea in anotaciones.splitlines():
        if not linea.strip():
            continue
        try:
            clase, x, y, w, h = map(float, linea.split())
        except ValueError as e:
            raise ValueError(f"Anotacion YOLO no valida: {linea!r}") from e
        if not np.isfinite([clase, x, y, w, h]).all() or clase != CLASE_PYRO or min(w, h) <= 0:
            raise ValueError(f"Clase o geometria Pyro no valida: {linea!r}")
        caja = np.array([x-w/2, y-h/2, x+w/2, y+h/2])
        if caja.min() < -TOL_COORD or caja.max() > 1+TOL_COORD:
            raise ValueError(f"Referencia fuera de imagen: {linea!r}")
        # Solo admitimos desviaciones de redondeo en el borde.
        caja = tuple(np.clip(caja, 0, 1))
        if caja[0] >= caja[2] or caja[1] >= caja[3]:
            raise ValueError(f"Referencia sin superficie: {linea!r}")
        cajas.append(caja)
    return cajas


def _validar_muestra(muestra):
    necesarias = {"tallo", "humo", "annotations", "camera"}
    if not necesarias.issubset(muestra.columns) or muestra.empty:
        raise ValueError("Muestra vacia o sin columnas necesarias.")
    if not muestra.tallo.is_unique or muestra.tallo.isna().any():
        raise ValueError("Identificadores de imagen duplicados o ausentes.")
    if muestra.camera.isna().any() or any(not isinstance(c, str) or not c.strip() for c in muestra.camera):
        raise ValueError("Identificadores de camara ausentes o invalidos.")
    for f in muestra.itertuples():
        _tallo_seguro(f.tallo)
        if _bool(f.humo) != bool(_referencias(f.annotations)):
            raise ValueError(f"Etiqueta y anotaciones incoherentes: {f.tallo}")


def _leer_manifiesto(ruta):
    # No convertir las anotaciones vacias de los negativos en NaN.
    return pd.read_csv(ruta, keep_default_na=False, dtype={"tallo": str, "camera": str, "partner": str, "annotations": str, "date": str, "sha256": str, "revision": str})


def _huellas_imagenes(muestra, carpeta):
    huellas = {}
    for f in muestra.itertuples():
        h = _hash_archivo(Path(carpeta) / "img" / f"{_tallo_seguro(f.tallo)}.jpg")
        if hasattr(f, "sha256") and f.sha256 != h:
            raise ValueError(f"La imagen difiere del manifiesto: {f.tallo}")
        huellas[f.tallo] = h
    return huellas


def _revision_pyro(revision):
    from huggingface_hub import HfApi
    if revision is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("revision debe ser el SHA completo del commit del dataset.")
        return revision
    tags = HfApi().list_repo_refs(REPOSITORIO, repo_type="dataset").tags
    revs = [t.target_commit for t in tags if t.name == VERSION]
    if len(revs) != 1 or not re.fullmatch(r"[0-9a-f]{40}", revs[0]):
        raise ValueError(f"No se pudo resolver el tag {VERSION} de forma inequivoca.")
    return revs[0]


def construir(carpeta, auditoria, semilla=42, *, revision=None):
    """Crea una muestra reproducible. Una cache antigua exige una carpeta nueva.

    Si auditoria incluye sha256, excluimos tambien copias de bytes identicos.
    Con solo ruta, el filtro se limita a nombre y camara/dia, no a similitud visual.
    Una revision explicita permite repetir exactamente el snapshot remoto.
    """
    carpeta = Path(carpeta)
    if "ruta" not in auditoria or auditoria.empty or auditoria.ruta.isna().any():
        raise ValueError("Se necesita una auditoria no vacia con rutas validas.")
    nuestras = {tallo(r).casefold() for r in auditoria.ruta}
    dias_nuestros = {d for t in nuestras if (d := camara_y_dia(t)) is not None}
    hashes = set()
    if "sha256" in auditoria:
        hashes = {str(v).lower() for v in auditoria.sha256.dropna() if re.fullmatch(r"[0-9a-fA-F]{64}", str(v))}
    manifiesto = carpeta / "manifiesto.csv"
    meta = carpeta / "manifiesto.csv.meta.json"
    base = {"esquema": ESQUEMA_CACHE, "codigo": _hash_archivo(__file__), "repo": REPOSITORIO, "version": VERSION,
            "ficheros": FICHEROS, "semilla": int(semilla), "max_humo": MAX_HUMO, "max_por_dia": MAX_POR_DIA,
            "auditoria": _hash_json([sorted(nuestras), sorted(hashes)]), "nombres_auditoria": len(nuestras),
            "huellas_auditoria": len(hashes), "versiones": _versiones("numpy", "pandas", "pyarrow", "pillow")}
    if manifiesto.exists():
        # Reutilizamos la revision registrada, no un tag que podria haberse movido.
        if not meta.is_file():
            raise ValueError("Manifiesto antiguo sin procedencia. Usa una carpeta externa nueva.")
        marca = _leer_json(meta)
        rev = marca.get("clave", {}).get("revision")
        clave = {**base, "revision": revision or rev}
        if not isinstance(rev, str) or not re.fullmatch(r"[0-9a-f]{40}", rev) or _leer_cache(manifiesto, clave) is None:
            raise ValueError("Manifiesto incompatible o alterado. Usa una carpeta externa nueva.")
        muestra = _leer_manifiesto(manifiesto)
        _validar_muestra(muestra)
        if set(muestra.revision) != {rev}:
            raise ValueError("Revision incoherente en el manifiesto.")
        _huellas_imagenes(muestra, carpeta)
        muestra["humo"] = muestra.humo.map(_bool)
        return muestra

    from huggingface_hub import hf_hub_download
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as e:
        raise ImportError("Pyro-SDIS requiere pyarrow en el entorno de entrenamiento.") from e
    rev = _revision_pyro(revision)
    clave = {**base, "revision": rev}
    carpeta.mkdir(parents=True, exist_ok=True)
    if (carpeta / "img").exists():
        raise ValueError("Ya existe img/ sin manifiesto valido. Usa una carpeta nueva.")
    # Solo conservamos metadatos en RAM. Los candidatos se escriben en disco temporal.
    with tempfile.TemporaryDirectory(prefix=".pyro-", dir=carpeta) as temporal:
        provisional = Path(temporal) / "img"
        provisional.mkdir()
        filas, vistos, por_hash = [], set(), {}
        descartes, repetidas, conflictos = [], [], set()
        for fichero in FICHEROS:
            ruta = hf_hub_download(REPOSITORIO, f"data/{fichero}.parquet", repo_type="dataset", revision=rev)
            for lote in ParquetFile(ruta).iter_batches(batch_size=64, columns=["image_name", "image", "annotations", "partner", "camera", "date"]):
                for f in lote.to_pylist():
                    nombre = f["image_name"]
                    if not isinstance(nombre, str) or "/" in nombre or "\\" in nombre or not nombre.lower().endswith(".jpg"):
                        raise ValueError(f"Nombre Pyro no valido: {nombre!r}")
                    t = _tallo_seguro(tallo(nombre))
                    dia = camara_y_dia(t.casefold())
                    if t.casefold() in nuestras or (dia is not None and dia in dias_nuestros):
                        continue
                    if dia is None:
                        raise ValueError(f"No se reconoce la camara y el dia de {t}.")
                    partner, camera, fecha = (f[k] for k in ("partner", "camera", "date"))
                    if any(not isinstance(v, str) or not v.strip() for v in (partner, camera, fecha)):
                        raise ValueError(f"Metadatos incompletos: {t}")
                    if dia != (f"{partner}_{camera}".casefold(), fecha[:10]):
                        raise ValueError(f"Nombre y metadatos camara/dia incoherentes: {t}")
                    anotaciones = f["annotations"]
                    try:
                        humo = bool(_referencias(anotaciones))
                    except ValueError as error:
                        # Apartamos la foto completa para no convertir una anotación inválida en fondo.
                        descartes.append({"tallo": t, "split_pyro": fichero.split("-")[0], "motivo": str(error)})
                        continue
                    datos = f["image"]["bytes"]
                    if not isinstance(datos, bytes) or not datos:
                        raise ValueError(f"Imagen sin bytes: {t}")
                    h = _huella(datos)
                    if h in hashes:
                        continue
                    if t.casefold() in vistos:
                        raise ValueError(f"Nombre Pyro duplicado: {t}")
                    vistos.add(t.casefold())
                    # No contamos dos veces los mismos bytes ni permitimos etiquetas contradictorias.
                    anterior = por_hash.get(h)
                    if anterior is not None:
                        if anterior != (partner, camera, anotaciones):
                            conflictos.add(h)
                        repetidas.append((t, fichero.split("-")[0], h))
                        continue
                    por_hash[h] = (partner, camera, anotaciones)
                    (provisional / f"{t}.jpg").write_bytes(datos)
                    filas.append(dict(tallo=t, humo=humo, annotations=anotaciones, partner=partner, camera=camera,
                                      date=fecha, split_pyro=fichero.split("-")[0], sha256=h, revision=rev, dia=dia))
        # Excluimos también la primera copia cuando dos anotaciones discrepan sobre los mismos píxeles.
        motivo_conflicto = "Copias idénticas con anotaciones o metadatos distintos"
        for fila in filas:
            if fila["sha256"] in conflictos:
                descartes.append({"tallo": fila["tallo"], "split_pyro": fila["split_pyro"], "motivo": motivo_conflicto})
        for t, split, h in repetidas:
            descartes.append({"tallo": t, "split_pyro": split, "motivo": motivo_conflicto if h in conflictos else "Copia idéntica"})
        todas = pd.DataFrame(fila for fila in filas if fila["sha256"] not in conflictos)
        if todas.empty or todas.humo.nunique() != 2:
            raise ValueError("La seleccion externa no contiene ambas clases.")
        # Conservamos el orden de grupos y el muestreo historico; sin groupby.apply.
        grupos = [g.sample(min(len(g), MAX_POR_DIA), random_state=semilla) for _, g in todas[todas.humo].groupby("dia", sort=True)]
        humo = pd.concat(grupos)
        humo = humo.sample(min(MAX_HUMO, len(humo)), random_state=semilla)
        muestra = pd.concat([todas[~todas.humo], humo], ignore_index=True)[COLUMNAS_MANIFIESTO]
        _validar_muestra(muestra)
        seleccion = set(muestra.tallo)
        for ruta in provisional.iterdir():
            if ruta.stem not in seleccion:
                ruta.unlink()
            else:
                with Image.open(ruta) as foto:
                    foto.load()
                    if foto.format != "JPEG" or foto.getexif().get(274, 1) != 1:
                        raise ValueError(f"Imagen no JPEG o con EXIF no trivial: {ruta.name}")
        # Publicamos primero las imagenes y despues el manifiesto verificado.
        provisional.replace(carpeta / "img")
        try:
            registro = pd.DataFrame(descartes, columns=["tallo", "split_pyro", "motivo"])
            _escribir(carpeta / "exclusiones_anotaciones.csv", registro.to_csv(index=False).encode("utf-8"))
            _guardar_cache(manifiesto, muestra.to_csv(index=False).encode("utf-8"), clave)
        except BaseException:
            manifiesto.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            shutil.rmtree(carpeta / "img")
            raise
    return muestra


def repartir_por_camara(muestra, semilla=42):
    """Mantiene el reparto historico por camera y verifica ambas clases.

    Un mismo identificador en dos partners permanece en el mismo grupo
    (criterio conservador). No garantiza independencia del YOLO original.
    """
    if muestra.empty or muestra.camera.isna().any() or any(not isinstance(c, str) or not c.strip() for c in muestra.camera):
        raise ValueError("Se necesitan identificadores de camara validos.")
    camaras = np.array(sorted(muestra.camera.unique()))
    if len(camaras) < 2:
        raise ValueError("Se necesitan al menos dos camaras.")
    np.random.default_rng(semilla).shuffle(camaras)
    ajuste = set(camaras[:len(camaras)//2])
    parte = np.where(muestra.camera.isin(ajuste), "A · ajuste", "B · prueba")
    humo = muestra.humo.map(_bool).to_numpy()
    for p in np.unique(parte):
        if len(np.unique(humo[parte == p])) != 2:
            raise ValueError(f"{p} no contiene ambas clases. Define un reparto antes de evaluar.")
    return parte


def _validar_predicciones(muestra, predicciones):
    if not isinstance(predicciones, dict) or set(predicciones) != set(muestra.tallo):
        raise ValueError("Las predicciones no corresponden a la muestra completa.")
    salida = {}
    for t, cajas in predicciones.items():
        salida[t] = []
        for caja in cajas:
            c = np.asarray(caja, dtype=float)
            if c.shape != (6,) or not np.isfinite(c).all() or c[0] not in (0, 1) or not 0 <= c[1] <= 1:
                raise ValueError(f"Prediccion YOLO no valida: {t}")
            x1, y1, x2, y2 = c[2:]
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError(f"Caja YOLO no valida: {t}")
            salida[t].append(c.tolist())
    return salida


def _clave_muestra(muestra, carpeta):
    datos = []
    for f in muestra.itertuples():
        fila = {"tallo": f.tallo, "camera": f.camera, "humo": _bool(f.humo), "annotations": f.annotations}
        for campo in ("partner", "date", "revision"):
            if hasattr(f, campo):
                fila[campo] = str(getattr(f, campo))
        datos.append(fila)
    return _hash_json({"filas": datos, "imagenes": _huellas_imagenes(muestra, carpeta)})


def predecir(muestra, carpeta, nombre, preprocesar=None):
    """YOLO en CPU, con los parametros de la demo y cache ligada a sus entradas.

    Las funciones de preprocesado arbitrarias no se cachean: su estado no
    necesariamente puede identificarse de forma reproducible.
    """
    from space import app
    _validar_muestra(muestra)
    _tallo_seguro(nombre)
    carpeta = Path(carpeta)
    cache = carpeta / f"pred_{nombre}.json"
    # Recargamos la configuracion y los pesos al comenzar una evaluacion nueva.
    app.configuracion.cache_clear()
    cfg = app.configuracion()
    pesos = Path(app.CARPETA) / "modelo.pt"
    huella = _hash_archivo(pesos)
    if cfg.get("sha256") != huella:
        raise ValueError("modelo.pt no coincide con la huella de config.json.")
    clave = {"esquema": ESQUEMA_CACHE, "muestra": _clave_muestra(muestra, carpeta),
             "pesos": huella, "config": _hash_json(cfg), "app": _hash_archivo(app.__file__),
             "codigo": _hash_archivo(__file__), "conf_minima": CONF_MINIMA,
             "preprocesar": "neblina" if preprocesar is quitar_neblina else "ninguno",
             "versiones": _versiones("numpy", "pillow", "torch", "ultralytics", "opencv-python")}
    cacheable = preprocesar is None or preprocesar is quitar_neblina
    if preprocesar is quitar_neblina:
        from space import verificacion
        clave["verificacion"] = _hash_archivo(verificacion.__file__)
    datos = _leer_cache(cache, clave) if cacheable else None
    if datos is not None:
        return _validar_predicciones(muestra, json.loads(datos))
    app.cargar_modelo.cache_clear()
    lado = int(cfg["lado_preparado"])
    if lado <= 0:
        raise ValueError("lado_preparado debe ser positivo.")
    salida = {}
    for f in muestra.itertuples():
        with Image.open(carpeta / "img" / f"{f.tallo}.jpg") as imagen:
            foto = app.a_rgb(imagen)
        foto.thumbnail((lado, lado), Image.Resampling.LANCZOS)
        if preprocesar is not None:
            foto = preprocesar(foto)
        salida[f.tallo] = app.inferir(foto, CONF_MINIMA)
    salida = _validar_predicciones(muestra, salida)
    if cacheable:
        _guardar_cache(cache, _json(salida).encode("utf-8"), clave)
    return salida


def quitar_neblina(foto, omega=0.85, radio=7, t_min=0.2):
    """Realce experimental por canal oscuro; no es parte de la demo."""
    from space.verificacion import _minimo_local
    if not isinstance(foto, Image.Image) or min(foto.size) <= 0:
        raise ValueError("Imagen no valida.")
    if not 0 <= omega <= 1 or not 0 < t_min <= 1 or isinstance(radio, bool) or not isinstance(radio, int) or radio < 0:
        raise ValueError("Parametros de canal oscuro no validos.")
    rgb = np.asarray(foto.convert("RGB"), dtype=float) / 255
    oscuro = _minimo_local(rgb.min(axis=2), radio)
    n = max(1, int(oscuro.size * 0.001))
    luz = rgb.reshape(-1, 3)[np.argsort(oscuro.ravel())[-n:]].max(axis=0)
    # Si un canal tiene luz atmosferica cero, la estimacion no es valida.
    # Fallamos de forma explicita, no fabricamos una imagen a partir de NaN.
    if np.any(luz <= 0):
        raise FloatingPointError("Canal oscuro: luz atmosferica nula en algun canal.")
    transmision = 1 - omega * _minimo_local((rgb / luz).min(axis=2), radio)
    limpia = (rgb - luz) / np.clip(transmision, t_min, 1)[..., None] + luz
    if not np.isfinite(limpia).all():
        raise FloatingPointError("Realce no finito.")
    return Image.fromarray((np.clip(limpia, 0, 1) * 255).astype(np.uint8))


def iou(a, b):
    ancho = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    alto = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    interseccion = ancho * alto
    return interseccion / max((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - interseccion, 1e-9)


def medir_cajas(muestra, carpeta, predicciones):
    """Caracteristicas y etiqueta de cada candidata, con IoU >= 0.30.

    No es un emparejamiento uno a uno de deteccion. Se mantienen los
    recortes de la imagen original y las formulas del verificador.
    """
    from space import verificacion as V, app
    _validar_muestra(muestra)
    predicciones = _validar_predicciones(muestra, predicciones)
    carpeta = Path(carpeta)
    cache = carpeta / "medidas_cajas.csv"
    columnas = V.NOMBRES + [f"clip_{g}" for g in V.FRASES] + ["tallo", "camera", "imagen_humo", "es_humo"]
    clip_cols = [f"clip_{g}" for g in V.FRASES]
    clave = {"esquema": ESQUEMA_CACHE, "muestra": _clave_muestra(muestra, carpeta), "predicciones": _hash_json(predicciones),
             "conf_cajas": CONF_CAJAS, "iou": IOU_HUMO, "codigo": _hash_archivo(__file__), "app": _hash_archivo(app.__file__),
             "verificacion": _hash_archivo(V.__file__), "clip_frases": _hash_archivo(V.ARCHIVO_FRASES),
             "clip": V.CLIP, "revision_clip": V.REV_CLIP, "versiones": _versiones("numpy", "pandas", "pillow", "torch", "transformers")}
    datos = _leer_cache(cache, clave)
    if datos is not None:
        tabla = pd.read_csv(io.BytesIO(datos), keep_default_na=False, dtype={"tallo": str, "camera": str}, float_precision="round_trip")
        if list(tabla.columns) == columnas and np.isfinite(tabla[V.NOMBRES + clip_cols].to_numpy(dtype=float)).all():
            tabla["imagen_humo"] = tabla.imagen_humo.map(_bool).astype(bool)
            return tabla
    if hasattr(getattr(V, "cargar_frases", None), "cache_clear"):
        V.cargar_frases.cache_clear()
    filas = []
    for f in muestra.itertuples():
        cajas = [c for c in predicciones[f.tallo] if c[0] == CLASE_YOLO and c[1] >= CONF_CAJAS]
        if not cajas:
            continue
        with Image.open(carpeta / "img" / f"{f.tallo}.jpg") as imagen:
            foto = app.a_rgb(imagen)
        mapas = V.preparar(foto)
        referencias = _referencias(f.annotations)
        clip = V.clip_recortes(foto, [c[2:] for c in cajas])
        if len(clip) != len(cajas):
            raise ValueError(f"CLIP no devolvio una puntuacion por caja: {f.tallo}")
        for caja, probabilidades in zip(cajas, clip):
            if set(probabilidades) != set(clip_cols):
                raise ValueError("Grupos CLIP incompatibles.")
            p = np.array([probabilidades[k] for k in clip_cols], dtype=float)
            if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.isclose(p.sum(), 1, atol=1e-4, rtol=0):
                raise ValueError("Puntuaciones CLIP no validas.")
            medidas = V.medidas(mapas, caja[2:], caja[1])
            medidas.update(probabilidades)
            medidas.update(tallo=f.tallo, camera=f.camera, imagen_humo=_bool(f.humo),
                           es_humo=float(max((iou(caja[2:], r) for r in referencias), default=0) >= IOU_HUMO))
            filas.append(medidas)
    tabla = pd.DataFrame(filas, columns=columnas)
    if not np.isfinite(tabla[V.NOMBRES + clip_cols].to_numpy(dtype=float)).all():
        raise ValueError("Caracteristicas no finitas.")
    _guardar_cache(cache, tabla.to_csv(index=False).encode("utf-8"), clave)
    return tabla


def puntuacion_por_imagen(muestra, cajas, columna):
    """Maximo por imagen; cero cuando no hay candidatos, como en el PR."""
    if not muestra.tallo.is_unique or muestra.tallo.isna().any():
        raise ValueError("Identificadores de imagen no validos.")
    if not set(cajas.tallo).issubset(set(muestra.tallo)):
        raise ValueError("Cajas ajenas a la muestra.")
    valores = cajas[columna].to_numpy(dtype=float)
    if not np.isfinite(valores).all() or (valores < 0).any() or (valores > 1).any():
        raise ValueError("Puntuaciones de cajas no validas.")
    return cajas.assign(**{columna: valores}).groupby("tallo")[columna].max().reindex(muestra.tallo).fillna(0).to_numpy(dtype=float)


def punto_con_avisos(puntuacion, humo, avisos, *, presentes=None):
    """Punto descriptivo de una curva, no seleccion de umbral para despliegue.

    Por defecto el cero es el centinela de ausencia de cajas. Con una mascara
    presentes se puede distinguir una caja con puntuacion exactamente cero.
    Devuelve NaN si el objetivo es inalcanzable y registra la tasa real (empates).
    """
    s = np.asarray(puntuacion, dtype=float)
    h = np.asarray(humo)
    if s.ndim != 1 or h.shape != s.shape or h.dtype.kind != "b" or not h.any() or h.all():
        raise ValueError("Se requieren puntuaciones alineadas y ambas clases booleanas.")
    if not np.isfinite(s).all() or (s < 0).any() or (s > 1).any() or not 0 <= avisos <= 1:
        raise ValueError("Puntuaciones u objetivo de avisos no validos.")
    p = s > 0 if presentes is None else np.asarray(presentes)
    if p.shape != s.shape or p.dtype.kind != "b" or np.any(~p & (s != 0)):
        raise ValueError("Mascara de candidatos no valida.")
    n = math.ceil(float(avisos) * int(h.sum()))
    positivas = np.sort(s[h & p])[::-1]
    if n > len(positivas):
        return {"umbral": None, "avisos": float("nan"), "falsas_alarmas": float("nan"), "alcanzable": False,
                "max_avisos": float((h & p).sum()/h.sum())}
    if n == 0:
        seleccion = np.zeros_like(h)
        umbral = None  # politica explicita: no avisar
    else:
        umbral = float(positivas[n-1])
        seleccion = p & (s >= umbral)
    return {"umbral": umbral, "avisos": float(seleccion[h].mean()), "falsas_alarmas": float(seleccion[~h].mean()),
            "alcanzable": True, "max_avisos": float((h & p).sum()/h.sum())}


def falsas_alarmas_con_avisos(puntuacion, humo, avisos):
    """Interfaz historica: devuelve solo la tasa de falsas alarmas."""
    return punto_con_avisos(puntuacion, humo, avisos)["falsas_alarmas"]
