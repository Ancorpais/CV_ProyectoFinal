"""Ejecutamos los pesos exportados a ONNX dentro de Gradio Lite."""

import asyncio
import base64
import json
import logging
import math
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path

import gradio as gr
import js
import numpy as np
from PIL import Image, UnidentifiedImageError
from pyodide.ffi import to_js

from app import (
    CLASES, COLUMNAS, a_rgb, casilla_verificar, configuracion,
    controles_florence, modulo_verificacion, nota_verificacion,
    presentar, verificar_humo,
)


CARPETA = Path(__file__).resolve().parent
AVISO_FORMATO = ("No podemos leer o preparar este archivo ({extension}) en el navegador. "
                 "Usa una fotografia en JPG, PNG, WebP, BMP, GIF o TIFF compatible.")
RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/"
CONFIANZA_EXPORTACION = 0.05  # exportar_modelo_web.py incluye NMS con este umbral.
_sesion = None


async def cargar_sesion():
    """Carga el motor WASM y el modelo exportado."""
    importar = js.Function.new("url", "return import(url)")
    ort = await importar(RUNTIME + "ort.wasm.min.mjs")
    ort.env.wasm.numThreads = 1
    ort.env.wasm.wasmPaths = RUNTIME
    pesos = to_js((CARPETA / "modelo.onnx").read_bytes())
    opciones = to_js({"executionProviders": ["wasm"]}, dict_converter=js.Object.fromEntries)
    sesion = await ort.InferenceSession.create(pesos, opciones)
    return ort, sesion


async def obtener_sesion():
    """Comparte la carga y permite reintentar si esta falla."""
    global _sesion
    if _sesion is None:
        _sesion = asyncio.create_task(cargar_sesion())
    tarea = _sesion
    try:
        # Cancelar una espera no cancela la carga compartida por otras consultas.
        return await asyncio.shield(tarea)
    except asyncio.CancelledError:
        if tarea.cancelled() and _sesion is tarea:
            _sesion = None
        raise
    except Exception:
        if _sesion is tarea:
            _sesion = None
        raise


def _preparar_rgb(original, config):
    """Aplica thumbnail, letterbox RGB y normalizacion CHW una sola vez."""
    entrada = original.copy()
    entrada.thumbnail((config["lado_preparado"],) * 2, Image.Resampling.LANCZOS)
    ancho, alto = entrada.size
    lado = config["lado_modelo"]
    escala = lado / max(ancho, alto)
    medida = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
    x = (lado - medida[0]) // 2
    y = (lado - medida[1]) // 2

    # Conservamos la interpolacion del PR, aproximada a la de YOLO local.
    redimensionada = entrada.transform(
        medida, Image.Transform.EXTENT, (0, 0, ancho, alto), Image.Resampling.BILINEAR
    )
    cuadrado = Image.new("RGB", (lado, lado), (114, 114, 114))
    cuadrado.paste(redimensionada, (x, y))
    canales = np.ascontiguousarray(np.asarray(cuadrado).transpose(2, 0, 1), dtype=np.float32)
    canales /= np.float32(255)
    # Ganancia nominal del letterbox, como en la inversion de YOLO.
    return canales, (x, y), (escala * ancho, escala * alto)


def preparar(imagen, config):
    """Prepara una imagen Pillow y conserva la interfaz anterior."""
    original = a_rgb(imagen)
    canales, relleno, dimensiones = _preparar_rgb(original, config)
    return original, canales, relleno, dimensiones


def validar_umbral(umbral):
    valor = float(umbral)