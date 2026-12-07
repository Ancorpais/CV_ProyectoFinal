"""Preparamos los archivos estáticos del Space con la distribución oficial de Gradio Lite."""

import base64
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen


ORIGEN = "https://registry.npmjs.org/@gradio/lite/-/lite-5.45.0.tgz"
INTEGRIDAD = "7ZkKvXxrHPa6c633WQjD4KM6IlDos9a+IFwLBhfoq7PTb3tKWarYcVr5OAEsOkzDob7hJiz2RoeubhQG9YCUDA=="
CARPETA = Path(__file__).resolve().parent
SITIO = CARPETA / "sitio"


def preparar():
    # Verificamos el paquete oficial por su huella antes de copiar los archivos web.
    with urlopen(ORIGEN, timeout=100) as respuesta:
        paquete = respuesta.read()
    if hashlib.sha512(paquete).digest() != base64.b64decode(INTEGRIDAD):
        raise ValueError("La distribución descargada difiere de Gradio Lite 5.45.0.")
    with tarfile.open(fileobj=io.BytesIO(paquete), mode="r:gz") as archivo:
        biblioteca = SITIO / "gradio-lite"
        biblioteca.mkdir(parents=True, exist_ok=True)
        (biblioteca / "LICENSE").write_bytes(archivo.extractfile("package/LICENSE").read())
        for elemento in archivo:
            ruta = PurePosixPath(elemento.name)
            if not elemento.isfile() or ruta.parts[:2] != ("package", "dist") or ruta.suffix == ".map":
                continue
            destino = SITIO.joinpath("gradio-lite", *ruta.parts[2:]).resolve()
            if not destino.is_relative_to((SITIO / "gradio-lite").resolve()):
                raise ValueError("Encontramos una ruta fuera de la carpeta de Gradio Lite.")
            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_bytes(archivo.extractfile(elemento).read())
    # Fijamos las dependencias de arranque compatibles con el Python de Gradio Lite.
    worker = SITIO / "gradio-lite/assets/webworker-S4bilnnk.js"
    codigo = worker.read_text(encoding="utf-8")
    original = "await E(s,i,r)"
    versiones = ["anyio==4.9.0", "fastapi==0.116.1", "starlette==0.47.3", "huggingface-hub==0.34.4"]
    if codigo.count(original) != 1:
        raise ValueError("La inicialización de Gradio Lite difiere de la versión esperada.")
    instalaciones = [f"await E(s,i,[{json.dumps(version)}])" for version in versiones]
    aviso = "// Fijamos las dependencias de arranque de Gradio Lite para la demo de fuego y humo.\n"
    worker.write_text(aviso + codigo.replace(original, ",".join([*instalaciones, original])), encoding="utf-8")
    # Reunimos la interfaz, las muestras y el modelo exportado en una carpeta lista para servir.
    for nombre in ["index.html", "app.py", "app_navegador.py", "verificacion.py", "verificador.json", "florence_web.mjs",
                   "clip_web.mjs", "clip_frases.json", "config.json", "modelo.onnx"]:
        shutil.copyfile(CARPETA / nombre, SITIO / nombre)
    shutil.copytree(CARPETA / "ejemplos", SITIO / "ejemplos", dirs_exist_ok=True)
    print("Preparamos la página, Gradio Lite y el modelo en sitio/.")


if __name__ == "__main__":
    preparar()
