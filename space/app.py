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
COLUMNAS = ["Clase", "Puntuación", "X mín.", "Y mín.", "X máx.", "Y máx."]
SIN_CLIP = "YOLO11s sin filtro"
CON_CLIP_S = "YOLO11s con CLIP"
CON_CLIP_N = "YOLO11n con filtro de humo (CLIP)"


@lru_cache(maxsize=1)
def configuracion():
    return json.loads((CARPETA / "config.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def modelos_demo():
    return json.loads((CARPETA / "modelos.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def config_clip_s():
    return json.loads((CARPETA / "clip_yolo11s.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def capa_clip_s():
    if __package__:
        from .clip_detecciones import CapaCLIP
    else:
        from clip_detecciones import CapaCLIP
    return CapaCLIP()


def presentar_fusion(original, revisadas):
    config = config_clip_s()
    cortes = config["umbrales"]
    conservadas = [caja for caja in revisadas if caja[1] >= cortes[caja[0]]]
    anotada, filas = marcar(original, conservadas)
    fuegos = sum(fila[0] == "fuego" for fila in filas)
    estado = (f"**{len(filas)} cajas** · {fuegos} de fuego · {len(filas)-fuegos} de humo · {CON_CLIP_S}"
              f" · Propuestas YOLO ≥ {config['propuestas']:.2f} · Cortes CLIP: fuego {cortes[0]:.4f}, humo {cortes[1]:.4f}")
    return anotada, estado, filas


@lru_cache(maxsize=3)
def cargar_modelo(archivo="modelo.pt"):
    # Cargamos una única copia de los pesos para todas las consultas de la página.
    from ultralytics import YOLO

    modelo = YOLO(str(CARPETA / archivo))
    assert tuple(modelo.names.values()) == CLASES
    return modelo


def a_rgb(imagen):
    # Corregimos la orientación EXIF y pasamos a RGB de 8 bits.
    imagen = ImageOps.exif_transpose(imagen)
    if imagen.mode.startswith("I"):
        # Pillow recorta a 255 los valores de 16 bits al convertir a RGB y la foto saldría blanca:
        # si la imagen usa ese rango, la reescalamos antes.
        entera = imagen.convert("I")
        if entera.getextrema()[1] > 255:
            entera = entera.point(lambda valor: valor / 257)
        imagen = entera.convert("L")
    return imagen.convert("RGB")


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


def inferir(entrada, umbral, archivo="modelo.pt"):
    # Pasamos una imagen por YOLO y devolvemos cajas normalizadas (clase, confianza, x1, y1, x2, y2).
    config = configuracion()
    resultado = cargar_modelo(archivo).predict(entrada, imgsz=config["lado_modelo"], conf=float(umbral),
                                        iou=config["iou_nms"], max_det=300, rect=False, half=False,
                                        device="cpu", verbose=False)[0]
    cajas = resultado.boxes.cpu()
    return list(zip(cajas.cls.int().tolist(), cajas.conf.tolist(), *cajas.xyxyn.numpy().T.tolist()))


def modulo_verificacion():
    if __package__:
        from . import verificacion
    else:
        import verificacion
    return verificacion


def verificar_humo(original, cajas, puntuaciones_clip, archivo=None):
    """Separamos las cajas de humo que el verificador confirma de las que atribuye a nubes, niebla u otros objetos."""
    verificacion = modulo_verificacion()
    modelo = verificacion.modelo_verificador(CARPETA / archivo) if archivo else verificacion.modelo_verificador()
    mapas = verificacion.preparar(original)
    humo = [c for c in cajas if c[0] == 1]
    conservadas = [c for c in cajas if c[0] != 1]
    for caja, clip in zip(humo, puntuaciones_clip):
        medidas = verificacion.medidas(mapas, caja[2:], caja[1])
        medidas.update(clip)
        if verificacion.puntuar(medidas, modelo) >= modelo["umbral"]:
            conservadas.append(caja)
    return conservadas, len(humo) - (len(conservadas) - (len(cajas) - len(humo)))


def nota_verificacion(descartadas):
    if descartadas == 0:
        return " · Verificación: ninguna caja de humo descartada"
    if descartadas == 1:
        return " · Verificación: 1 caja de humo descartada como nube, niebla u otro objeto"
    return f" · Verificación: {descartadas} cajas de humo descartadas como nube, niebla u otro objeto"


def casilla_verificar(publicados=False):
    if publicados:
        return gr.Radio([SIN_CLIP, CON_CLIP_S, CON_CLIP_N], value=SIN_CLIP, label="Detector",
                        info="Cambia de modo para comparar la misma foto. YOLO11s con CLIP usa los cortes de validación para fuego y humo.")
    return gr.Checkbox(value=False, label="Verificar el humo (descartar nubes y niebla)",
                       info="Revisa cada caja de humo con medidas de visión clásica y con CLIP. La primera vez descarga el modelo CLIP.")


def detectar(imagen, umbral, verificar=False, modelo_demo=None):
    if imagen is None:
        raise gr.Error("Sube una imagen o selecciona uno de los ejemplos.")
    config = configuracion()
    original = a_rgb(imagen)
    entrada = original.copy()
    entrada.thumbnail((config["lado_preparado"],) * 2, Image.Resampling.LANCZOS)
    cajas = inferir(entrada, umbral, modelo_demo["pesos"]) if modelo_demo else inferir(entrada, umbral)
    nota = ""
    if verificar:
        clip = modulo_verificacion().clip_recortes(original, [c[2:] for c in cajas if c[0] == 1])
        cajas, descartadas = verificar_humo(original, cajas, clip, modelo_demo["verificador"] if modelo_demo else None)
        nota = nota_verificacion(descartadas)
    salida, estado, filas = presentar(original, cajas, umbral)
    nombre = " · " + modelo_demo["nombre"] if modelo_demo else ""
    return salida, estado.rstrip(".") + nota + nombre, filas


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
    publicados = (CARPETA / "modelos.json").is_file()
    modelos = modelos_demo() if publicados else {}

    def predecir(imagen, umbral, modo=SIN_CLIP):
        if publicados and modo == CON_CLIP_S:
            if imagen is None:
                raise gr.Error("Sube una imagen o selecciona uno de los ejemplos.")
            original = a_rgb(imagen)
            entrada = original.copy()
            entrada.thumbnail((config["lado_preparado"],) * 2, Image.Resampling.LANCZOS)
            candidatas = inferir(entrada, config_clip_s()["propuestas"], modelos["principal"]["pesos"])
            revisadas = capa_clip_s().puntuar(entrada, candidatas) if candidatas else []
            return presentar_fusion(original, revisadas)
        verificar = modo is True or modo == CON_CLIP_N
        modelo = modelos.get("con_filtro" if verificar else "principal")
        return detectar(imagen, umbral, verificar, modelo)

    ejemplo_inicial = CARPETA / config["ejemplos"][0]["archivo"]
    with Image.open(ejemplo_inicial) as foto:
        anotada, resumen, detecciones = predecir(foto, config["confianza"])
    with gr.Blocks(title="Detección de fuego y humo", analytics_enabled=False) as demo:
        gr.Markdown("# Detección de fuego y humo\nElige un ejemplo o sube una fotografía para localizar llamas y humo con YOLO11 y describir la escena con Florence-2.")
        with gr.Row():
            entrada = gr.Image(value=str(ejemplo_inicial), type="pil", image_mode=None, label="Fotografía", sources=["upload", "clipboard"],
                               height=335, interactive=True)
            salida = gr.Image(value=anotada, type="pil", format="png", label="Detecciones del modelo", height=335, interactive=False)
        with gr.Row():
            umbral = gr.Slider(0.05, 0.95, value=config["confianza"], step=0.01, label="Confianza mínima",
                              info=f"Elegimos {config['confianza']:.2f} en validación. Baja el umbral para mostrar más cajas.", scale=3)
            boton = gr.Button("Detectar fuego y humo", variant="primary", scale=1)
        verificar = casilla_verificar(publicados)
        estado = gr.Markdown(resumen)
        boton_texto, textos = controles_florence("La primera descripción descarga los modelos. Después reutilizamos la copia local.")
        tarea_texto = boton_texto.click(describir_foto, entrada, textos, api_name="describir", concurrency_limit=1)
        entrada.change(lambda: ("", ""), outputs=textos, cancels=[tarea_texto], queue=False, api_visibility="private")
        tabla = gr.Dataframe(value=detecciones, headers=COLUMNAS, datatype=["str"] + ["number"]*5,
                             label="Coordenadas de YOLO en píxeles de la imagen original", interactive=False)
        boton.click(predecir, [entrada, umbral, verificar], [salida, estado, tabla], api_name="detectar", concurrency_limit=1)
        verificar.change(lambda modo: gr.update(interactive=modo != CON_CLIP_S), verificar, umbral,
                         queue=False, api_visibility="private").then(
            predecir, [entrada, umbral, verificar], [salida, estado, tabla], concurrency_limit=1, api_visibility="private")
        # Limpiamos la predicción anterior cuando el usuario cambia la foto o el umbral.
        gr.on(triggers=[entrada.input, umbral.input], fn=lambda: (None, "Pulsa **Detectar fuego y humo** para actualizar el resultado.", []),
              inputs=[], outputs=[salida, estado, tabla], queue=False, api_visibility="private")
        # Al soltar el deslizador recalculamos las cajas sin obligar a pulsar el botón.
        umbral.release(predecir, [entrada, umbral, verificar], [salida, estado, tabla], concurrency_limit=1, api_visibility="private")
        fotos = list(config["ejemplos"])
        if publicados:
            fotos[1] = {**fotos[1], "titulo": "Humo lejano"}
            fotos.insert(1, {"archivo": "ejemplos/humo_pyro.jpg", "titulo": "Ejemplo de humo"})
        ejemplos = [[str(CARPETA / e["archivo"]), config["confianza"], SIN_CLIP if publicados else False] for e in fotos]
        gr.Examples(examples=ejemplos, inputs=[entrada, umbral, verificar], outputs=[salida, estado, tabla],
                    fn=predecir, run_on_click=True, cache_examples=False, preload=False,
                    example_labels=[e["titulo"] for e in fotos], label="Ejemplos")
        medida = modelos["principal"]["map_test"] if publicados else config["map_test"]
        gr.Markdown(f"**Proyecto académico** · Evaluamos {config['imagenes_test']} imágenes de test y obtenemos "
                    f"una mAP50–95 de {medida:.3f} con el detector principal. Una imagen sin cajas también puede contener un incendio. "
                    "[Ver el notebook ejecutado en GitHub](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/Deteccion_fuego_y_humo_ejecucion.ipynb)")
    return demo


if __name__ == "__main__":
    # Servimos la aplicación en la interfaz que corresponde al entorno de ejecución.
    servidor = "0.0.0.0" if os.getenv("SPACE_ID") else os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    crear_demo().queue().launch(server_name=servidor, share=False, footer_links=[],
        theme=gr.themes.Soft(primary_hue="orange", secondary_hue="slate", font=["Source Sans 3", "Arial", "sans-serif"]),
        css=".gradio-container {max-width:1120px !important; margin:auto} h1 {letter-spacing:-.035em}")
