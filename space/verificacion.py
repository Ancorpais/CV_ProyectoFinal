"""Verificador de humo: confianza YOLO, vision clasica, CLIP y regresion logistica.

Conservamos las formulas y el orden de las 19 caracteristicas usadas para ajustar
verificador.json. Las medidas clasicas son heuristicas, no pruebas de incendio.
Las funciones compartidas solo necesitan NumPy y Pillow; PyTorch y Transformers
se importan al ejecutar CLIP localmente. La web usa su propio encoder visual.
"""

import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

LADO_ANALISIS = 320
DIM_CLIP = 512
LOTE_CLIP = 8
CARPETA = Path(__file__).resolve().parent
CLIP = "openai/clip-vit-base-patch32"
REV_CLIP = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
FRASES = {
    "humo": ["a photo of a thin column of smoke rising from a forest fire", "a photo of wildfire smoke over hills"],
    "nube": ["a photo of clouds in the sky", "a photo of low clouds over mountains"],
    "niebla": ["a photo of fog in a valley", "a photo of mist"],
    "otro": ["a photo of a camera mount or a pole", "a photo of trees and hills",
             "a blurry photo with water drops on the lens"],
}
ARCHIVO_FRASES = CARPETA / "clip_frases.json"
ARCHIVO_MODELO = CARPETA / "verificador.json"
CACHE = os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", ".trabajo/florence-hf")) / "hub"


def _numero(valor, nombre):
    if isinstance(valor, (bool, np.bool_)) or not isinstance(valor, (int, float, np.integer, np.floating)):
        raise ValueError(f"{nombre}: se esperaba un numero real.")
    try:
        valor = float(valor)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{nombre}: numero fuera de rango.") from error
    if not math.isfinite(valor):
        raise ValueError(f"{nombre}: numero no finito.")
    return valor


def _array_numerico(valores, forma, nombre):
    try:
        datos = np.asarray(valores)
        if datos.shape != forma or datos.dtype.kind not in "iuf":
            raise ValueError(f"{nombre}: se esperaba un array numerico de forma {forma}.")
        datos = datos.astype(float, copy=False)
    except (TypeError, OverflowError, ValueError) as error:
        raise ValueError(f"{nombre}: valores o dimensiones no validos; forma esperada {forma}.") from error
    if not np.isfinite(datos).all():
        raise ValueError(f"{nombre}: contiene valores no finitos.")
    return datos


def _validar_foto(foto):
    if not isinstance(foto, Image.Image) or min(foto.size) <= 0:
        raise ValueError("Se necesita una imagen Pillow no vacia.")


def _validar_caja(caja):
    datos = _array_numerico(caja, (4,), "Caja normalizada")
    x1, y1, x2, y2 = map(float, datos)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Caja invalida: coordenadas entre 0 y 1, con superficie positiva.")
    return x1, y1, x2, y2


# Primera senal: YOLO y vision clasica. No cambiar estas formulas sin reevaluar.
def _suavizar(matriz, radio=2):
    # Media en una ventana cuadrada con sumas acumuladas (filtro de caja, sesión 1 §3.1).
    relleno = np.pad(matriz, radio + 1, mode="edge")
    acumulada = relleno.cumsum(0).cumsum(1)
    lado = 2 * radio + 1
    suma = (acumulada[lado:, lado:] - acumulada[:-lado, lado:] - acumulada[lado:, :-lado] + acumulada[:-lado, :-lado])
    return (suma / lado ** 2)[: matriz.shape[0], : matriz.shape[1]]


def _minimo_local(matriz, radio=3):
    # Erosión en escala de grises (mínimo en una ventana cuadrada, sesión 2 §4): base del canal oscuro.
    relleno = np.pad(matriz, radio, mode="edge")
    alto, ancho = matriz.shape
    salida = np.full_like(matriz, np.inf)
    for di in range(2 * radio + 1):
        for dj in range(2 * radio + 1):
            salida = np.minimum(salida, relleno[di:di + alto, dj:dj + ancho])
    return salida


def preparar(foto):
    """Calculamos una vez por foto los mapas que comparten todas las cajas."""
    _validar_foto(foto)
    copia = foto.convert("RGB")
    copia.thumbnail((LADO_ANALISIS, LADO_ANALISIS), Image.Resampling.BICUBIC)
    rgb = np.asarray(copia, dtype=float) / 255
    gris = rgb @ np.array([0.299, 0.587, 0.114])
    maximo, minimo = rgb.max(axis=2), rgb.min(axis=2)
    saturacion = np.where(maximo > 0, (maximo - minimo) / np.maximum(maximo, 1e-6), 0)
    suave = _suavizar(gris)
    # Sobel horizontal y vertical sobre la imagen suavizada (sesión 1 §3.2)
    gx = np.zeros_like(suave)
    gy = np.zeros_like(suave)
    gx[1:-1, 1:-1] = ((suave[:-2, 2:] + 2 * suave[1:-1, 2:] + suave[2:, 2:])
                      - (suave[:-2, :-2] + 2 * suave[1:-1, :-2] + suave[2:, :-2]))
    gy[1:-1, 1:-1] = ((suave[2:, :-2] + 2 * suave[2:, 1:-1] + suave[2:, 2:])
                      - (suave[:-2, :-2] + 2 * suave[:-2, 1:-1] + suave[:-2, 2:]))
    bordes = np.hypot(gx, gy)
    # Canal oscuro (He et al.): mínimo de color en un entorno; alto en zonas con niebla o neblina
    oscuro = _minimo_local(minimo)
    # Horizonte aproximado: primera fila con un borde fuerte y mediana entre columnas.
    # Es una heuristica, no una segmentacion del horizonte real.
    umbral_borde = np.percentile(bordes, 90)
    fuertes = bordes > umbral_borde
    alto = gris.shape[0]
    horizonte = np.where(fuertes.any(axis=0), fuertes.argmax(axis=0), alto).astype(float)
    ventana = max(3, gris.shape[1] // 20)
    horizonte = np.array([np.median(horizonte[max(0, i - ventana): i + ventana + 1]) for i in range(len(horizonte))])
    return {"gris": gris, "saturacion": saturacion, "rgb": rgb, "bordes": bordes, "oscuro": oscuro,
            "horizonte": horizonte / alto, "neblina_foto": float(np.median(oscuro))}


def _zona(mapa, caja):
    alto, ancho = mapa.shape[:2]
    x1, y1, x2, y2 = caja
    i1, i2 = int(np.clip(y1 * alto, 0, alto - 1)), int(np.clip(np.ceil(y2 * alto), 1, alto))
    j1, j2 = int(np.clip(x1 * ancho, 0, ancho - 1)), int(np.clip(np.ceil(x2 * ancho), 1, ancho))
    return mapa[i1:max(i2, i1 + 1), j1:max(j2, j1 + 1)], (i1, max(i2, i1 + 1), j1, max(j2, j1 + 1))


def medidas(mapas, caja, confianza):
    """Medidas de una caja de humo (coordenadas normalizadas x1, y1, x2, y2)."""
    caja = _validar_caja(caja)
    confianza = _numero(confianza, "confianza YOLO")
    if not 0 <= confianza <= 1:
        raise ValueError("La confianza YOLO debe estar entre 0 y 1.")
    x1, y1, x2, y2 = caja
    ancho_c, alto_c = max(x2 - x1, 1e-4), max(y2 - y1, 1e-4)
    gris, (i1, i2, j1, j2) = _zona(mapas["gris"], caja)
    alto, ancho = mapas["gris"].shape
    # Anillo alrededor de la caja, del mismo grosor que la mitad de la caja
    mi, mj = max(1, (i2 - i1) // 2), max(1, (j2 - j1) // 2)
    exterior = mapas["gris"][max(0, i1 - mi): min(alto, i2 + mi), max(0, j1 - mj): min(ancho, j2 + mj)]
    suma_ext, n_ext = exterior.sum() - gris.sum(), exterior.size - gris.size
    media_anillo = suma_ext / n_ext if n_ext > 0 else gris.mean()
    horizonte = mapas["horizonte"][j1:j2]
    rgb = mapas["rgb"][i1:i2, j1:j2]
    resultado = {
        "confianza": confianza,
        "area": ancho_c * alto_c,
        "alargamiento": float(np.log(alto_c / ancho_c)),
        "toca_borde": float(x1 < 0.01 or y1 < 0.01 or x2 > 0.99 or y2 > 0.99),
        "altura_centro": (y1 + y2) / 2,
        "base_bajo_horizonte": float(np.mean(y2 > horizonte + 0.02)),
        "parte_sobre_horizonte": float(np.clip((horizonte.mean() - y1) / alto_c, 0, 1)),
        "contraste_anillo": float(gris.mean() - media_anillo),
        "contraste_interno": float(gris.std()),
        "bordes": float(_zona(mapas["bordes"], caja)[0].mean()),
        "saturacion": float(_zona(mapas["saturacion"], caja)[0].mean()),
        "azul": float((rgb[..., 2] - rgb[..., 0]).mean()),
        "brillo": float(gris.mean()),
        "neblina_caja": float(_zona(mapas["oscuro"], caja)[0].mean()),
        "neblina_foto": mapas["neblina_foto"],
    }
    if not all(math.isfinite(v) for v in resultado.values()):
        raise ValueError("Las medidas de vision clasica no son finitas.")
    return resultado


NOMBRES = ["confianza", "area", "alargamiento", "toca_borde", "altura_centro", "base_bajo_horizonte",
           "parte_sobre_horizonte", "contraste_anillo", "contraste_interno", "bordes", "saturacion", "azul",
           "brillo", "neblina_caja", "neblina_foto"]


NOMBRES_CLIP = [f"clip_{grupo}" for grupo in FRASES]
NOMBRES_HIBRIDO = NOMBRES + NOMBRES_CLIP


def _parametros_modelo(modelo, *, completo=False):
    """Valida los parametros y conserva la correspondencia por orden de nombre."""
    if not isinstance(modelo, dict):
        raise ValueError("El modelo logistico debe ser un diccionario.")
    nombres = modelo.get("nombres")
    if (not isinstance(nombres, (list, tuple)) or not nombres
            or any(not isinstance(n, str) or n not in NOMBRES_HIBRIDO for n in nombres)
            or len(set(nombres)) != len(nombres)):
        raise ValueError("Nombres de caracteristicas desconocidos, ausentes o duplicados.")
    if completo and list(nombres) != NOMBRES_HIBRIDO:
        raise ValueError("El verificador desplegado debe contener las 19 caracteristicas en su orden original.")
    forma = (len(nombres),)
    medias = _array_numerico(modelo.get("medias"), forma, "Medias")
    escalas = _array_numerico(modelo.get("escalas"), forma, "Escalas")
    pesos = _array_numerico(modelo.get("pesos"), forma, "Pesos")
    if np.any(escalas <= 0):
        raise ValueError("Todas las escalas de estandarizacion deben ser positivas.")
    sesgo = _numero(modelo.get("sesgo"), "Sesgo")
    if completo or "umbral" in modelo:
        umbral = _numero(modelo.get("umbral"), "Umbral")
        if not 0 <= umbral <= 1:
            raise ValueError("El umbral del verificador debe estar entre 0 y 1.")
    return nombres, medias, escalas, pesos, sesgo


def puntuar(vector_medidas, modelo):
    """Puntuacion logistica de una caja; no es una probabilidad calibrada de incendio."""
    nombres, medias, escalas, pesos, sesgo = _parametros_modelo(modelo)
    try:
        valores = [_numero(vector_medidas[n], n) for n in nombres]
    except KeyError as error:
        raise ValueError(f"Falta la caracteristica {error.args[0]}.") from error
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            x = (np.array(valores) - medias) / escalas
            z = float(x @ pesos + sesgo)
        except FloatingPointError as error:
            raise ValueError("La regresion logistica produjo un valor no valido.") from error
    if not math.isfinite(z):
        raise ValueError("La regresion logistica produjo un logit no finito.")
    # Sigmoide estable: nunca calculamos exp() de un numero positivo enorme.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


# Segunda senal: CLIP sobre el recorte de cada caja, con su contexto.
def ventana_recorte(caja, ancho, alto):
    """Amplia un 50 % por lado, con un minimo de 32 px y el redondeo del PR."""
    x1, y1, x2, y2 = _validar_caja(caja)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0
           for v in (ancho, alto)):
        raise ValueError("Dimensiones de imagen no validas.")
    margen_x = max((x2 - x1) * 0.5, 32 / ancho)
    margen_y = max((y2 - y1) * 0.5, 32 / alto)
    ventana = (int(max(0, x1 - margen_x) * ancho), int(max(0, y1 - margen_y) * alto),
               int(min(1, x2 + margen_x) * ancho), int(min(1, y2 + margen_y) * alto))
    if ventana[2] <= ventana[0] or ventana[3] <= ventana[1]:
        raise ValueError("El recorte CLIP no tiene superficie.")
    return ventana


def _textos_grupos():
    return ([f for lista in FRASES.values() for f in lista],
            [g for g, lista in FRASES.items() for _ in lista])


def fusionar_clip_yolo11s(clase, confianza, afinidades, grupos):
    # Combinamos la confianza de YOLO con la diferencia entre la mejor frase propia y la mejor alternativa.
    propia = grupos == ("fuego", "humo")[clase]
    margen = float(afinidades[propia].max() - afinidades[~propia].max())
    p = np.clip(confianza, 1e-7, 1 - 1e-7)
    logit = np.log(p / (1 - p)) + 0.5 * margen
    return float(np.exp(-np.logaddexp(0, -logit)))


def validar_frases(datos):
    """Comprueba la estructura y la referencia del JSON sin modificar sus valores."""
    if not isinstance(datos, dict) or datos.get("modelo") != CLIP or datos.get("revision") != REV_CLIP:
        raise ValueError("Modelo o revision de los embeddings de texto incompatible.")
    textos, grupos = _textos_grupos()
    if datos.get("frases") != textos or datos.get("grupos") != grupos:
        raise ValueError("Las frases y grupos CLIP no coinciden con el experimento original.")
    escala = _numero(datos.get("escala"), "Escala CLIP")
    if escala <= 0:
        raise ValueError("La escala CLIP debe ser positiva.")
    vectores = _array_numerico(datos.get("vectores"), (len(textos), DIM_CLIP), "Embeddings de texto")
    with np.errstate(over="ignore", invalid="ignore"):
        normas = np.linalg.norm(vectores, axis=1)
    if not np.allclose(normas, 1, rtol=0, atol=1e-4):
        raise ValueError("Los embeddings de texto deben estar normalizados (norma L2 cercana a 1).")
    if len(np.unique(vectores, axis=0)) != len(textos):
        raise ValueError("Hay embeddings de texto duplicados.")
    return datos


def cargar_frases():
    return validar_frases(json.loads(ARCHIVO_FRASES.read_text(encoding="utf-8")))


@lru_cache(maxsize=2)
def cargar_clip(dispositivo="cpu"):
    from transformers import CLIPModel, CLIPProcessor

    procesador = CLIPProcessor.from_pretrained(CLIP, revision=REV_CLIP, cache_dir=CACHE, trust_remote_code=False)
    # La revision fijada contiene pytorch_model.bin, no model.safetensors.
    modelo = CLIPModel.from_pretrained(
        CLIP, revision=REV_CLIP, cache_dir=CACHE, use_safetensors=False, weights_only=True,
        trust_remote_code=False
    ).eval()
    return modelo.to(dispositivo), procesador


def _normalizar_embeddings(vectores, cantidad):
    """Valida y normaliza una matriz de embeddings PyTorch (solo entorno local)."""
    import torch

    if not isinstance(vectores, torch.Tensor) or tuple(vectores.shape) != (cantidad, DIM_CLIP):
        raise ValueError(f"CLIP debe devolver {cantidad} embeddings de {DIM_CLIP} dimensiones.")
    if not vectores.is_floating_point() or not torch.isfinite(vectores).all().item():
        raise ValueError("CLIP devolvio embeddings no validos.")
    normas = vectores.norm(dim=-1, keepdim=True)
    if not torch.isfinite(normas).all().item() or (normas <= 0).any().item():
        raise ValueError("CLIP devolvio embeddings que no se pueden normalizar.")
    return vectores / normas


def exportar_frases(ruta=ARCHIVO_FRASES):
    """Regenera el JSON solo si se llama expresamente; valida antes de sustituirlo."""
    import torch

    modelo, procesador = cargar_clip()
    textos, grupos = _textos_grupos()
    with torch.inference_mode():
        vectores = modelo.text_projection(modelo.text_model(
            **procesador(text=textos, return_tensors="pt", padding=True)
        ).pooler_output)
        vectores = _normalizar_embeddings(vectores, len(textos))
        escala = modelo.logit_scale.exp().item()
    datos = {"modelo": CLIP, "revision": REV_CLIP, "frases": textos, "grupos": grupos,
             "escala": round(escala, 4), "vectores": [[round(v, 6) for v in fila] for fila in vectores.tolist()]}
    validar_frases(datos)
    ruta = Path(ruta)
    temporal = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=ruta.parent,
                                         prefix=f".{ruta.name}.", suffix=".tmp", delete=False) as archivo:
            temporal = Path(archivo.name)
            json.dump(datos, archivo, ensure_ascii=False, allow_nan=False)
        os.replace(temporal, ruta)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)
    return datos


def agrupar(probabilidades, grupos):
    """Suma las nueve puntuaciones en los cuatro grupos originales, sin recalibrar."""
    _, esperados = _textos_grupos()
    if list(grupos) != esperados:
        raise ValueError("Los grupos CLIP no coinciden con el orden original de las nueve frases.")
    valores = _array_numerico(probabilidades, (len(esperados),), "Probabilidades CLIP")
    if np.any((valores < 0) | (valores > 1)):
        raise ValueError("Las probabilidades CLIP deben estar entre 0 y 1.")
    if not math.isclose(float(valores.sum()), 1.0, rel_tol=0, abs_tol=1e-4):
        raise ValueError("Las probabilidades CLIP deben sumar aproximadamente uno.")
    salida = {f"clip_{g}": 0.0 for g in FRASES}
    for p, g in zip(valores, esperados):
        salida[f"clip_{g}"] += float(p)
    return salida


def clip_recortes(foto, cajas, *, tamano_lote=LOTE_CLIP):
    """Calcula CLIP por lotes de recortes, conservando el orden de las cajas."""
    cajas = list(cajas)
    if not cajas:
        return []
    _validar_foto(foto)
    if (isinstance(tamano_lote, (bool, np.bool_))
            or not isinstance(tamano_lote, (int, np.integer)) or tamano_lote <= 0):
        raise ValueError("El tamano de lote CLIP debe ser un entero positivo.")
    ventanas = [ventana_recorte(caja, *foto.size) for caja in cajas]
    datos = cargar_frases()
    # Validamos las cajas y el JSON antes de cargar los pesos.
    import torch

    modelo, procesador = cargar_clip()
    resultado = []
    with torch.inference_mode():
        for inicio in range(0, len(ventanas), tamano_lote):
            recortes = []
            try:
                for ventana in ventanas[inicio:inicio + tamano_lote]:
                    recortes.append(foto.crop(ventana))
                vectores = modelo.visual_projection(modelo.vision_model(
                    **procesador(images=recortes, return_tensors="pt")
                ).pooler_output)
                vectores = _normalizar_embeddings(vectores, len(recortes))
                textos = torch.tensor(datos["vectores"], dtype=vectores.dtype, device=vectores.device)
                # Mismo orden de operaciones que el PR: escala por vector, producto y softmax.
                probabilidades = (datos["escala"] * vectores @ textos.T).softmax(-1)
                if tuple(probabilidades.shape) != (len(recortes), len(datos["grupos"])):
                    raise ValueError("Dimensiones inesperadas en las probabilidades de CLIP.")
                resultado.extend(agrupar(fila, datos["grupos"]) for fila in probabilidades.cpu().numpy())
            finally:
                for recorte in recortes:
                    recorte.close()
    return resultado


@lru_cache(maxsize=1)
def modelo_verificador(archivo=None):
    ruta = ARCHIVO_MODELO if archivo is None else Path(archivo)
    modelo = json.loads(ruta.read_text(encoding="utf-8"))
    _parametros_modelo(modelo, completo=True)
    return modelo
