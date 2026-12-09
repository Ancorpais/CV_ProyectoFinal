"""Preparamos los archivos estaticos del Space con Gradio Lite 5.45.0.

La nueva compilacion se construye en una carpeta temporal junto a sitio/.
Si falla la preparacion, conservamos el sitio anterior. Ejecutar una sola
preparacion a la vez y, preferiblemente, con el servidor local detenido.
"""

import base64
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen


ORIGEN = "https://registry.npmjs.org/@gradio/lite/-/lite-5.45.0.tgz"
INTEGRIDAD = "7ZkKvXxrHPa6c633WQjD4KM6IlDos9a+IFwLBhfoq7PTb3tKWarYcVr5OAEsOkzDob7hJiz2RoeubhQG9YCUDA=="
CARPETA = Path(__file__).resolve().parent
SITIO = CARPETA / "sitio"

ARCHIVOS = (
    "index.html", "app.py", "app_navegador.py", "verificacion.py",
    "verificador.json", "florence_web.mjs", "clip_web.mjs",
    "clip_frases.json", "config.json", "modelo.onnx",
)
EJEMPLOS = ("ejemplos/ejemplo_1.jpg", "ejemplos/ejemplo_2.jpg")
WORKER = "assets/webworker-S4bilnnk.js"
VERSIONES = (
    "anyio==4.9.0",
    "fastapi==0.116.1",
    "starlette==0.47.3",
    "huggingface-hub==0.34.4",
)


def comprobar_archivos(carpeta, nombres):
    """Detectamos archivos ausentes o vacios antes de construir el sitio."""
    incorrectos = []
    for nombre in nombres:
        ruta = carpeta / nombre
        if not ruta.is_file() or ruta.stat().st_size == 0:
            incorrectos.append(nombre)
    if incorrectos:
        raise ValueError(
            f"Archivos ausentes o vacios en {carpeta}: "
            + ", ".join(incorrectos)
        )


def comprobar_proyecto(carpeta):
    comprobar_archivos(carpeta, (*ARCHIVOS, *EJEMPLOS))

    # Un puntero de Git LFS no contiene los pesos reales de ONNX.
    with (carpeta / "modelo.onnx").open("rb") as modelo:
        if modelo.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("modelo.onnx es un puntero Git LFS, no el modelo exportado.")

    # Comprobamos la sintaxis de los JSON sin modificar sus valores.
    for nombre in ("config.json", "verificador.json", "clip_frases.json"):
        datos = json.loads((carpeta / nombre).read_text(encoding="utf-8"))
        if not isinstance(datos, dict):
            raise ValueError(f"{nombre} debe contener un objeto JSON.")
        if nombre == "config.json":
            ejemplos = datos.get("ejemplos")
            if not isinstance(ejemplos, list) or not all(isinstance(e, dict) for e in ejemplos):
                raise ValueError("config.json no contiene una lista valida de ejemplos.")
            if tuple(e.get("archivo") for e in ejemplos) != EJEMPLOS:
                raise ValueError("Los ejemplos de config.json no coinciden con index.html.")


def descargar_paquete():
    """Descargamos y verificamos los bytes del paquete antes de extraerlo."""
    with urlopen(ORIGEN, timeout=100) as respuesta:
        paquete = respuesta.read()
    if hashlib.sha512(paquete).digest() != base64.b64decode(INTEGRIDAD, validate=True):
        raise ValueError("La distribucion descargada difiere de Gradio Lite 5.45.0.")
    return paquete


def extraer_biblioteca(paquete, biblioteca):
    """Extraemos exclusivamente archivos regulares de dist/ y la licencia."""
    biblioteca.mkdir(parents=True, exist_ok=False)
    raiz = biblioteca.resolve()
    escritos = set()

    with tarfile.open(fileobj=io.BytesIO(paquete), mode="r:gz") as archivo:
        for elemento in archivo:
            ruta = PurePosixPath(elemento.name)
            if elemento.name == "package/LICENSE":
                if not elemento.isfile():
                    raise ValueError("La licencia del paquete no es un archivo regular.")
                partes = ("LICENSE",)