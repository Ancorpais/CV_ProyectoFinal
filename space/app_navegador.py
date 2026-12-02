"""Ejecutamos los pesos exportados a ONNX dentro de Gradio Lite."""

import asyncio
import base64
from io import BytesIO
from pathlib import Path

import gradio as gr
import js
import numpy as np
from PIL import Image, ImageOps
from pyodide.ffi import to_js

from app import COLUMNAS, configuracion, controles_florence, presentar


CARPETA = Path(__file__).resolve().parent
RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/"
_sesion = None


async def cargar_sesion():
    # Compartimos la descarga del motor y la carga de los pesos entre todas las fotografías.
    importar = js.Function.new("url", "return import(url)")
    ort = await importar(RUNTIME + "ort.wasm.min.mjs")
    ort.env.wasm.numThreads = 1
    ort.env.wasm.wasmPaths = RUNTIME
    pesos = to_js((CARPETA / "modelo.onnx").read_bytes())
    opciones = to_js({"executionProviders": ["wasm"]}, dict_converter=js.Object.fromEntries)
    sesion = await ort.InferenceSession.create(pesos, opciones)
    return ort, sesion


def preparar(imagen, config):
    # Corregimos la orientación y reducimos la imagen del mismo modo que en la demo local.
    original = ImageOps.exif_transpose(imagen).convert("RGB")
    entrada = original.copy()
    entrada.thumbnail((config["lado_preparado"],) * 2, Image.Resampling.LANCZOS)
    ancho, alto = entrada.size
    lado = config["lado_modelo"]
    escala = lado / max(ancho, alto)
    medida = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
    # Centramos la fotografía en el mismo fondo gris que utiliza YOLO al completar los bordes.
    x = (lado - medida[0]) // 2
    y = (lado - medida[1]) // 2
    redimensionada = entrada.transform(medida, Image.Transform.EXTENT, (0, 0, ancho, alto), Image.Resampling.BILINEAR)
    cuadrado = Image.new("RGB", (lado, lado), (114, 114, 114))
    cuadrado.paste(redimensionada, (x, y))
    canales = np.ascontiguousarray(np.asarray(cuadrado).transpose(2, 0, 1), dtype=np.float32) / 255
    return original, canales, (x, y), (escala * ancho, escala * alto)


async def detectar(imagen, umbral):
    global _sesion
    if imagen is None:
        raise gr.Error("Sube una fotografía o elige uno de los dos ejemplos.")
    if _sesion is None:
        _sesion = asyncio.create_task(cargar_sesion())
    try:
        ort, sesion = await _sesion
    except Exception:
        _sesion = None
        raise
    original, canales, (x, y), (ancho, alto) = preparar(imagen, configuracion())
    tensor = ort.Tensor.new("float32", to_js(canales.ravel()), to_js([1, *canales.shape]))
    entradas = to_js({"images": tensor}, dict_converter=js.Object.fromEntries)
    resultado = await sesion.run(entradas)
    salida = resultado.output0
    try:
        # Recuperamos las cajas del modelo y deshacemos el relleno antes de dibujar.
        filas = np.asarray(salida.data.to_py()).reshape(-1, 6)
        cajas = [(int(clase), float(confianza), (x1-x)/ancho, (y1-y)/alto, (x2-x)/ancho, (y2-y)/alto)
                 for x1, y1, x2, y2, confianza, clase in filas if confianza > float(umbral)]
        return presentar(original, cajas, umbral)
    finally:
        tensor.dispose()
        salida.dispose()


def figura(imagen, titulo):
    # Incrustamos la vista en la página para mostrar los píxeles calculados en este navegador.
    vista = imagen.copy()
    vista.thumbnail((1280, 960), Image.Resampling.LANCZOS)
    datos = BytesIO()
    vista.save(datos, format="PNG")
    contenido = base64.b64encode(datos.getvalue()).decode("ascii")
    return (f'<figure class="foto-modelo"><figcaption>{titulo}</figcaption>'
            f'<img alt="{titulo}" src="data:image/png;base64,{contenido}"></figure>')


async def analizar_archivo(archivo, umbral):
    with Image.open(archivo) as imagen:
        foto = ImageOps.exif_transpose(imagen).convert("RGB")
    anotada, resumen, filas = await detectar(foto, umbral)
    return figura(foto, "Fotografía original"), figura(anotada, "Detecciones del modelo"), resumen, filas


async def describir_archivo(archivo):
    yield "Cargamos Florence y leemos la fotografía…", ""
    try:
        # Leemos la foto original y pasamos sus píxeles al modelo que se ejecuta en el navegador.
        importar = js.Function.new("url", "return import(url)")
        modulo = await importar((CARPETA / "url_florence.txt").read_text().strip())
        with Image.open(archivo) as imagen:
            foto = ImageOps.exif_transpose(imagen).convert("RGB")
            foto.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        ingles = await modulo.describir(to_js(foto.tobytes()), foto.width, foto.height)
    except Exception as error:
        print(f"No pudimos cargar o ejecutar Florence: {error}")
        yield "No pudimos generar la descripción. Comprueba la conexión y vuelve a pulsar el botón.", ""
        return
    yield "Traducimos la descripción al español…", ingles
    try:
        yield await modulo.traducir(ingles), ingles
    except Exception as error:
        print(f"No pudimos traducir el texto de Florence: {error}")
        yield "No pudimos traducir la descripción. Puedes leer el original en inglés o volver a intentarlo.", ingles


config = configuracion()
ejemplos = [str(CARPETA / Path(e["archivo"]).name) for e in config["ejemplos"]]
estilo = (".gradio-container {max-width:1120px!important;margin:auto} "
          ".foto-modelo {margin:0}.foto-modelo figcaption {font-weight:600;margin:0 0 .45rem} "
          ".foto-modelo img {object-fit:contain;width:100%;height:clamp(210px,32vw,350px);"
          "background:#f4f4f3;border-radius:8px}")
tema = gr.themes.Soft(primary_hue="orange", font=["Source Sans 3", "Arial", "sans-serif"], font_mono=["monospace"])
with gr.Blocks(title="Detección de fuego y humo", theme=tema, css=estilo) as demo:
    gr.Markdown("# Detección de fuego y humo\nElige un ejemplo o sube una fotografía para localizar llamas y humo con YOLO11 y describir la escena con Florence-2.")
    archivo = gr.State(ejemplos[0])
    with gr.Row():
        subir = gr.UploadButton("Subir una fotografía", file_types=["image"], type="filepath")
        muestra_fuego = gr.Button("Ejemplo de fuego")
        muestra_humo = gr.Button("Ejemplo de humo")
    with gr.Row():
        with Image.open(ejemplos[0]) as inicial:
            foto = gr.HTML(figura(inicial, "Fotografía original"))
        anotada = gr.HTML()
    with gr.Row():
        umbral = gr.Slider(0.05, 0.95, value=config["confianza"], step=0.01, label="Confianza mínima", scale=3)
        boton = gr.Button("Detectar fuego y humo", variant="primary", scale=1)
    estado = gr.Markdown("Cargamos el detector y calculamos el primer ejemplo…")
    boton_texto, textos = controles_florence("La primera descripción descarga unos 350 MB de modelos. Procesamos la foto en tu navegador.")
    tarea_texto = boton_texto.click(describir_archivo, archivo, textos)
    tabla = gr.Dataframe(headers=COLUMNAS, datatype=["str"] + ["number"] * 5, label="Coordenadas de YOLO en píxeles", interactive=False)
    entradas = [archivo, umbral]
    salidas = [foto, anotada, estado, tabla]
    demo.load(analizar_archivo, entradas, salidas)
    boton.click(analizar_archivo, entradas, salidas)
    # Limpiamos la descripción al cambiar de fotografía y la conservamos al ajustar el umbral de YOLO.
    subir.upload(lambda ruta: (ruta, "", ""), subir, [archivo, *textos], cancels=[tarea_texto]).then(analizar_archivo, entradas, salidas)
    muestra_fuego.click(lambda: (ejemplos[0], "", ""), outputs=[archivo, *textos], cancels=[tarea_texto]).then(analizar_archivo, entradas, salidas)
    muestra_humo.click(lambda: (ejemplos[1], "", ""), outputs=[archivo, *textos], cancels=[tarea_texto]).then(analizar_archivo, entradas, salidas)
    umbral.input(lambda: ("", "Pulsa **Detectar fuego y humo** para actualizar el resultado.", []),
                 outputs=[anotada, estado, tabla], queue=False)
    gr.Markdown(f"Evaluamos {config['imagenes_test']} imágenes de test y obtuvimos una mAP50–95 de {config['map_test']:.3f}. "
                "Una imagen sin cajas también puede contener un incendio. "
                "[Ver el notebook ejecutado en GitHub](https://github.com/Ancorpais/CV_ProyectoFinal/blob/4eb78d4f7556001cf6487d7512794e64a0d86198/Deteccion_fuego_y_humo.ipynb)")
demo.launch()
