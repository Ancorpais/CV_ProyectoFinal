"""Probamos en Gradio el detector entrenado en el notebook."""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from PIL import Image, ImageDraw, ImageFont, ImageOps


CARPETA = Path(__file__).resolve().parent
CLASES = ("fuego", "humo")
COLORES = ("#a83e16", "#186681")
COLUMNAS = ["Clase", "Confianza", "X mín.", "Y mín.", "X máx.", "Y máx."]


@lru_cache(maxsize=1)
def configuracion():
    return json.loads((CARPETA / "config.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def cargar_modelo():
    # Cargamos una única copia de los pesos para todas las consultas de la página.
    from ultralytics import YOLO

    modelo = YOLO(str(CARPETA / "modelo.pt"))
    assert tuple(modelo.names.values()) == CLASES
    return modelo


def marcar(imagen, predicciones):
    # Dibujamos las coordenadas normalizadas sobre la imagen a su resolución original.
    salida = imagen.convert("RGB").copy()
    dibujo = ImageDraw.Draw(salida)
    ancho, alto = salida.size
    tamano = max(12, round(max(salida.size) / 50))
    fuente = ImageFont.load_default(size=tamano)
    filas = []
    for clase, confianza, x1, y1, x2, y2 in predicciones:
        pixeles = [max(0, min(limite-1, round(valor*limite))) for valor, limite in
                   zip((x1, y1, x2, y2), (ancho, alto, ancho, alto))]
        izquierda, arriba, derecha, abajo = pixeles
        color = COLORES[int(clase)]
        etiqueta = f"{CLASES[int(clase)]} {confianza:.2f}"
        dibujo.rectangle(pixeles, outline=color, width=max(2, tamano//6))
        ancho_texto = int(dibujo.textlength(etiqueta, font=fuente)) + 8
        x = max(0, min(izquierda, ancho - ancho_texto))
        y = max(0, arriba - tamano - 6)
        dibujo.rectangle([x, y, x+ancho_texto, y+tamano+5], fill=color)
        dibujo.text((x+4, y+2), etiqueta, font=fuente, fill="white")
        filas.append([CLASES[int(clase)], round(float(confianza), 3), izquierda, arriba, derecha, abajo])
    return salida, filas


def detectar(imagen, umbral):
    if imagen is None:
        raise gr.Error("Sube una imagen o selecciona uno de los ejemplos.")
    config = configuracion()
    original = ImageOps.exif_transpose(imagen).convert("RGB")
    entrada = original.copy()
    entrada.thumbnail((config["lado_preparado"],) * 2, Image.Resampling.LANCZOS)
    resultado = cargar_modelo().predict(entrada, imgsz=config["lado_modelo"], conf=float(umbral),
                                        iou=config["iou_nms"], max_det=300, rect=False, half=False,
                                        device="cpu", verbose=False)[0]
    cajas = resultado.boxes.cpu()
    predicciones = zip(cajas.cls.int().tolist(), cajas.conf.tolist(), *cajas.xyxyn.numpy().T)
    return presentar(original, predicciones, umbral)


def presentar(original, predicciones, umbral):
    # Mostramos los mismos colores, coordenadas y recuentos en la aplicación local y en el navegador.
    salida, filas = marcar(original, predicciones)
    fuegos = sum(fila[0] == "fuego" for fila in filas)
    palabra = "detección" if len(filas) == 1 else "detecciones"
    estado = f"**{len(filas)} {palabra}** · {fuegos} de fuego · {len(filas)-fuegos} de humo · Umbral {umbral:.2f}"
    if not filas:
        estado = f"**Sin detecciones** por encima del umbral {umbral:.2f}."
    return salida, estado, filas


def controles_florence(primera_descarga):
    gr.Markdown("### Descripción con Florence-2")
    boton = gr.Button("Describir con Florence")
    espanol = gr.Textbox(label="Descripción en español", lines=3, interactive=False, info=primera_descarga)
    with gr.Accordion("Ver el original en inglés", open=False):
        ingles = gr.Textbox(label="Texto de Florence-2", lines=3, interactive=False)
    return boton, [espanol, ingles]


def describir_foto(imagen):
    if imagen is None:
        raise gr.Error("Sube una fotografía o selecciona un ejemplo para describirlo.")
    if __package__:
        from .florence import describir_en_ingles, traducir_al_espanol
    else:
        from florence import describir_en_ingles, traducir_al_espanol
    # Mostramos el texto original en cuanto Florence termina de leer la imagen.
    yield "Cargamos Florence y leemos la fotografía…", ""
    try:
        ingles = describir_en_ingles(imagen)
    except Exception:
        logging.exception("Fallo al describir la imagen con Florence")
        yield "No pudimos generar la descripción. Comprueba la conexión y vuelve a pulsar el botón.", ""
        return
    yield "Traducimos la descripción al español…", ingles
    try:
        yield traducir_al_espanol(ingles), ingles
    except Exception:
        logging.exception("Fallo al traducir la descripción de Florence")
        yield "No pudimos traducir la descripción. Puedes leer el original en inglés o volver a intentarlo.", ingles


def crear_demo():
    config = configuracion()
    ejemplo_inicial = CARPETA / config["ejemplos"][0]["archivo"]
    with Image.open(ejemplo_inicial) as foto:
        anotada, resumen, detecciones = detectar(foto, config["confianza"])
    with gr.Blocks(title="Detección de fuego y humo", analytics_enabled=False) as demo:
        gr.Markdown("# Detección de fuego y humo\nElige un ejemplo o sube una fotografía para localizar llamas y humo con YOLO11 y describir la escena con Florence-2.")
        with gr.Row():
            entrada = gr.Image(value=str(ejemplo_inicial), type="pil", label="Fotografía", sources=["upload", "clipboard"],
                               height=335, interactive=True)
            salida = gr.Image(value=anotada, type="pil", format="png", label="Detecciones del modelo", height=335, interactive=False)
        with gr.Row():
            umbral = gr.Slider(0.05, 0.95, value=config["confianza"], step=0.01, label="Confianza mínima",
                              info=f"Elegimos {config['confianza']:.2f} en validación. Baja el umbral para mostrar más cajas.", scale=3)
            boton = gr.Button("Detectar fuego y humo", variant="primary", scale=1)
        estado = gr.Markdown(resumen)
        boton_texto, textos = controles_florence("La primera descripción descarga los modelos. Después reutilizamos la copia local.")
        tarea_texto = boton_texto.click(describir_foto, entrada, textos, api_name="describir", concurrency_limit=1)
        entrada.change(lambda: ("", ""), outputs=textos, cancels=[tarea_texto], queue=False, api_visibility="private")
        tabla = gr.Dataframe(value=detecciones, headers=COLUMNAS, datatype=["str"] + ["number"]*5,
                             label="Coordenadas de YOLO en píxeles de la imagen original", interactive=False)
        boton.click(detectar, [entrada, umbral], [salida, estado, tabla], api_name="detectar", concurrency_limit=1)
        # Limpiamos la predicción anterior cuando el usuario cambia la foto o el umbral.
        gr.on(triggers=[entrada.input, umbral.input], fn=lambda: (None, "Pulsa **Detectar fuego y humo** para actualizar el resultado.", []),
              inputs=[], outputs=[salida, estado, tabla], queue=False, api_visibility="private")
        ejemplos = [[str(CARPETA / e["archivo"]), config["confianza"]] for e in config["ejemplos"]]
        gr.Examples(examples=ejemplos, inputs=[entrada, umbral], outputs=[salida, estado, tabla],
                    fn=detectar, run_on_click=True, cache_examples=False, preload=False,
                    example_labels=[e["titulo"] for e in config["ejemplos"]], label="Ejemplos del test")
        gr.Markdown(f"**Proyecto académico** · Evaluamos {config['imagenes_test']} imágenes de test y obtenemos "
                    f"una mAP50–95 de {config['map_test']:.3f}. Una imagen sin cajas también puede contener un incendio. "
                    "[Ver el notebook ejecutado en GitHub](https://github.com/Ancorpais/CV_ProyectoFinal/blob/d0f35a131c7d0e10ab320887d583693cb5d0ee88/Deteccion_fuego_y_humo.ipynb)")
    return demo


if __name__ == "__main__":
    # Servimos la aplicación en la interfaz que corresponde al entorno de ejecución.
    servidor = "0.0.0.0" if os.getenv("SPACE_ID") else os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    crear_demo().queue().launch(server_name=servidor, share=False, footer_links=[],
        theme=gr.themes.Soft(primary_hue="orange", secondary_hue="slate", font=["Source Sans 3", "Arial", "sans-serif"]),
        css=".gradio-container {max-width:1120px !important; margin:auto} h1 {letter-spacing:-.035em}")
