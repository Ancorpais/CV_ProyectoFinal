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
    # Cargamos los pesos y el procesador públicos una vez, al pedir la primera descripción.
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    precision = torch.float16 if dispositivo == "cuda" else torch.float32
    procesador = AutoProcessor.from_pretrained(FLORENCE, revision=REV_FLORENCE, cache_dir=CACHE, trust_remote_code=False)
    modelo = Florence2ForConditionalGeneration.from_pretrained(
        FLORENCE, revision=REV_FLORENCE, cache_dir=CACHE, dtype=precision, use_safetensors=True
    ).to(dispositivo).eval()
    return procesador, modelo


@lru_cache(maxsize=1)
def cargar_traductor():
    # Cargamos el traductor inglés-español cuando ya tenemos una frase que traducir.
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TRADUCTOR, revision=REV_TRADUCTOR, cache_dir=CACHE)
    modelo = AutoModelForSeq2SeqLM.from_pretrained(
        TRADUCTOR, revision=REV_TRADUCTOR, cache_dir=CACHE, use_safetensors=False, weights_only=True
    ).eval()
    return tokenizer, modelo


def describir_en_ingles(imagen):
    import torch

    # Pedimos una descripción de los píxeles originales antes de dibujar las cajas de YOLO.
    if __package__:
        from .app import a_rgb
    else:
        from app import a_rgb
    procesador, modelo = cargar_florence()
    foto = a_rgb(imagen)
    foto.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    entradas = procesador(text=TAREA, images=foto, return_tensors="pt").to(modelo.device, modelo.dtype)
    with torch.inference_mode():
        ids = modelo.generate(**entradas, max_new_tokens=64, num_beams=1, do_sample=False)
    texto = procesador.batch_decode(ids, skip_special_tokens=False)[0]
    return procesador.post_process_generation(texto, task=TAREA, image_size=foto.size)[TAREA].strip()


def traducir_al_espanol(texto):
    import torch

    tokenizer, modelo = cargar_traductor()
    with torch.inference_mode():
        ids = modelo.generate(**tokenizer(texto, return_tensors="pt"), max_new_tokens=96, num_beams=1, do_sample=False)
    return tokenizer.decode(ids[0], skip_special_tokens=True).strip()
