"""Describimos una fotografía con Florence-2 y traducimos su texto al español."""

import os
from functools import lru_cache
from pathlib import Path

from PIL import Image


TAREA = "<DETAILED_CAPTION>"
FLORENCE = "florence-community/Florence-2-base-ft"
REV_FLORENCE = "0b03b6f15a4a211370fb204aee4e7dd48887ea37"
TRADUCTOR = "Helsinki-NLP/opus-mt-en-es"
REV_TRADUCTOR = "5bc4493d463cf000c1f0b50f8d56886a392ed4ab"
CACHE = os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", ".trabajo/florence-hf")) / "hub"


@lru_cache(maxsize=1)
def cargar_florence():
    # Cargamos los pesos y el procesador públicos al pedir la primera descripción.
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    precision = torch.float16 if dispositivo == "cuda" else torch.float32
    procesador = AutoProcessor.from_pretrained(
        FLORENCE, revision=REV_FLORENCE, cache_dir=CACHE, trust_remote_code=False
    )
    modelo = Florence2ForConditionalGeneration.from_pretrained(
        FLORENCE, revision=REV_FLORENCE, cache_dir=CACHE,
        dtype=precision, use_safetensors=True
    ).to(dispositivo).eval()
    return procesador, modelo


@lru_cache(maxsize=1)
def cargar_traductor():
    # Cargamos el traductor inglés-español cuando ya tenemos una frase que traducir.
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        TRADUCTOR, revision=REV_TRADUCTOR, cache_dir=CACHE, trust_remote_code=False
    )
    # Esta revisión solo ofrece los pesos PyTorch en formato .bin.
    # Conservamos la carga restringida de pesos y la revisión fijada.
    modelo = AutoModelForSeq2SeqLM.from_pretrained(
        TRADUCTOR, revision=REV_TRADUCTOR, cache_dir=CACHE,
        use_safetensors=False, weights_only=True, trust_remote_code=False
    ).to("cpu").eval()
    return tokenizer, modelo


def _texto_valido(texto, mensaje):
    """Rechaza valores no textuales o vacíos, sin inventar una descripción."""
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError(mensaje)
    return texto.strip()


def describir_en_ingles(imagen):
    """Describe la imagen original con la misma preparación RGB que YOLO."""
    if not isinstance(imagen, Image.Image):
        raise ValueError("Florence necesita una imagen válida de Pillow.")

    # Importación diferida para evitar una dependencia circular al iniciar la app.
    if __package__:
        from .app import a_rgb
    else:
        from app import a_rgb

    # Validamos y preparamos la fotografía antes de descargar o cargar los pesos.
    foto = a_rgb(imagen)
    foto.thumbnail((1280, 1280), Image.Resampling.LANCZOS)

    import torch

    procesador, modelo = cargar_florence()
    entradas = procesador(text=TAREA, images=foto, return_tensors="pt")
    # BatchFeature.to mueve los tensores al dispositivo y convierte los flotantes
    # a la precisión del modelo, sin convertir los identificadores de tokens.
    entradas = entradas.to(modelo.device, modelo.dtype)
    with torch.inference_mode():
        ids = modelo.generate(**entradas, max_new_tokens=64, num_beams=1, do_sample=False)

    texto = procesador.batch_decode(ids, skip_special_tokens=False)[0]
    resultado = procesador.post_process_generation(
        texto, task=TAREA, image_size=foto.size
    )
    if not isinstance(resultado, dict) or TAREA not in resultado:
        raise ValueError("Florence no devolvió el resultado de la tarea solicitada.")
    return _texto_valido(resultado[TAREA], "Florence devolvió una descripción vacía o inválida.")


def traducir_al_espanol(texto):
    """Traduce una descripción válida sin ocultar errores de inferencia."""
    texto = _texto_valido(texto, "No hay una descripción válida para traducir.")

    import torch

    tokenizer, modelo = cargar_traductor()
    entradas = tokenizer(texto, return_tensors="pt").to(modelo.device)
    with torch.inference_mode():
        ids = modelo.generate(**entradas, max_new_tokens=96, num_beams=1, do_sample=False)
    traduccion = tokenizer.decode(ids[0], skip_special_tokens=True)
    return _texto_valido(traduccion, "El traductor devolvió un texto vacío o inválido.")
