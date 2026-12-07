"""Medidas de visión clásica para distinguir el humo de un incendio de la niebla y las nubes.

Para cada caja de humo que propone YOLO calculamos medidas sencillas de la propia imagen (sesiones 1 y 2 de CV):
tamaño y forma de la caja, posición respecto al horizonte, contraste con lo que la rodea, textura (bordes de
Sobel), color en HSV y neblina (canal oscuro). Un modelo lineal pequeño, ajustado con falsas alarmas reales de
cámaras forestales, combina esas medidas con la confianza de YOLO y da una puntuación de humo verificado.

Solo usamos numpy y Pillow para que el mismo código funcione en la demo local y en la del navegador.
"""

import numpy as np

LADO_ANALISIS = 320  # trabajamos sobre una copia pequeña: las medidas son globales y así es rápido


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
    copia = foto.convert("RGB")
    copia.thumbnail((LADO_ANALISIS, LADO_ANALISIS))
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
    # Horizonte: en cada columna, primera fila (desde arriba) con un borde fuerte; mediana entre columnas vecinas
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
    return {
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


NOMBRES = ["confianza", "area", "alargamiento", "toca_borde", "altura_centro", "base_bajo_horizonte",
           "parte_sobre_horizonte", "contraste_anillo", "contraste_interno", "bordes", "saturacion", "azul",
           "brillo", "neblina_caja", "neblina_foto"]


def puntuar(vector_medidas, modelo):
    """Probabilidad de humo verificado con un modelo logístico {medias, escalas, pesos, sesgo}."""
    x = (np.array([vector_medidas[n] for n in modelo["nombres"]]) - np.array(modelo["medias"])) / np.array(modelo["escalas"])
    return float(1 / (1 + np.exp(-(x @ np.array(modelo["pesos"]) + modelo["sesgo"]))))


# ---------------------------------------------------------------------------------------------------------
# Segunda señal: CLIP sobre el recorte de cada caja (con margen de contexto)
# Comparamos el recorte con frases de humo, nube, niebla y otros objetos. Los vectores de las frases se
# calculan una vez (clip_frases.json) para que la demo del navegador no tenga que cargar el modelo de texto.
# ---------------------------------------------------------------------------------------------------------
import json
import os
from functools import lru_cache
from pathlib import Path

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


def ventana_recorte(caja, ancho, alto):
    """Caja ampliada un 50 % por cada lado (y al menos 32 píxeles) para que CLIP vea el contexto."""
    x1, y1, x2, y2 = caja
    margen_x, margen_y = max((x2 - x1) * 0.5, 32 / ancho), max((y2 - y1) * 0.5, 32 / alto)
    return (int(max(0, x1 - margen_x) * ancho), int(max(0, y1 - margen_y) * alto),
            int(min(1, x2 + margen_x) * ancho), int(min(1, y2 + margen_y) * alto))


@lru_cache(maxsize=1)
def cargar_clip():
    from transformers import CLIPModel, CLIPProcessor

    modelo = CLIPModel.from_pretrained(CLIP, revision=REV_CLIP, cache_dir=CACHE, use_safetensors=False).eval()
    return modelo, CLIPProcessor.from_pretrained(CLIP, revision=REV_CLIP, cache_dir=CACHE)


def exportar_frases(ruta=ARCHIVO_FRASES):
    import torch

    modelo, procesador = cargar_clip()
    textos = [f for lista in FRASES.values() for f in lista]
    with torch.inference_mode():
        vectores = modelo.text_projection(modelo.text_model(**procesador(text=textos, return_tensors="pt", padding=True)).pooler_output)
        vectores = vectores / vectores.norm(dim=-1, keepdim=True)
        escala = modelo.logit_scale.exp().item()
    datos = {"modelo": CLIP, "revision": REV_CLIP, "frases": textos, "grupos": [g for g, l in FRASES.items() for _ in l],
             "escala": round(escala, 4), "vectores": [[round(v, 6) for v in fila] for fila in vectores.tolist()]}
    Path(ruta).write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    return datos


def agrupar(probabilidades, grupos):
    """Sumamos la probabilidad de las frases de cada grupo: clip_humo, clip_nube, clip_niebla, clip_otro."""
    salida = {f"clip_{g}": 0.0 for g in FRASES}
    for p, g in zip(probabilidades, grupos):
        salida[f"clip_{g}"] += float(p)
    return salida


def clip_recortes(foto, cajas):
    """Probabilidades de CLIP por grupo para el recorte de cada caja (demo local y notebook)."""
    import torch

    if not cajas:
        return []
    datos = json.loads(ARCHIVO_FRASES.read_text(encoding="utf-8"))
    modelo, procesador = cargar_clip()
    recortes = [foto.crop(ventana_recorte(c, *foto.size)) for c in cajas]
    with torch.inference_mode():
        vectores = modelo.visual_projection(modelo.vision_model(**procesador(images=recortes, return_tensors="pt")).pooler_output)
        vectores = vectores / vectores.norm(dim=-1, keepdim=True)
        probabilidades = (datos["escala"] * vectores @ torch.tensor(datos["vectores"]).T).softmax(-1).numpy()
    return [agrupar(fila, datos["grupos"]) for fila in probabilidades]


@lru_cache(maxsize=1)
def modelo_verificador():
    return json.loads(ARCHIVO_MODELO.read_text(encoding="utf-8"))
