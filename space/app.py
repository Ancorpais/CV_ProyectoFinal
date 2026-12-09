            try:
                clip = modulo_verificacion().clip_recortes(original, cajas_humo)
                filtradas, descartadas = verificar_humo(original, cajas, clip)
                nota = nota_verificacion(descartadas)
                cajas = filtradas
            except Exception:
                # Si el componente opcional falla, conservamos las detecciones de YOLO.
                logging.exception("Fallo en el verificador de humo")
                nota = (" · Verificación no disponible. "
                        "Se muestran las detecciones originales de YOLO")

    salida, estado, filas = presentar(original, cajas, umbral)
    return salida, estado.rstrip(".") + nota, filas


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
            entrada = gr.Image(value=str(ejemplo_inicial), type="pil", image_mode=None, label="Fotografía", sources=["upload", "clipboard"],
                               height=335, interactive=True)
            salida = gr.Image(value=anotada, type="pil", format="png", label="Detecciones del modelo", height=335, interactive=False)
        with gr.Row():
            umbral = gr.Slider(0.05, 0.95, value=config["confianza"], step=0.01, label="Confianza mínima",
                              info=f"Elegimos {config['confianza']:.2f} en validación. Baja el umbral para mostrar más cajas.", scale=3)
            boton = gr.Button("Detectar fuego y humo", variant="primary", scale=1)
        verificar = casilla_verificar()
        estado = gr.Markdown(resumen)
        boton_texto, textos = controles_florence("La primera descripción descarga los modelos. Después reutilizamos la copia local.")
        tarea_texto = boton_texto.click(describir_foto, entrada, textos, api_name="describir", concurrency_limit=1)
        entrada.change(lambda: ("", ""), outputs=textos, cancels=[tarea_texto], queue=False, api_visibility="private")
        tabla = gr.Dataframe(value=detecciones, headers=COLUMNAS, datatype=["str"] + ["number"]*5,
                             label="Coordenadas de YOLO en píxeles de la imagen original", interactive=False)
        boton.click(detectar, [entrada, umbral, verificar], [salida, estado, tabla], api_name="detectar", concurrency_limit=1)
        verificar.input(detectar, [entrada, umbral, verificar], [salida, estado, tabla], concurrency_limit=1, api_visibility="private")
        # Limpiamos la predicción anterior cuando el usuario cambia la foto o el umbral.
        gr.on(triggers=[entrada.input, umbral.input], fn=lambda: (None, "Pulsa **Detectar fuego y humo** para actualizar el resultado.", []),
              inputs=[], outputs=[salida, estado, tabla], queue=False, api_visibility="private")
        # Al soltar el deslizador recalculamos las cajas sin obligar a pulsar el botón.
        umbral.release(detectar, [entrada, umbral, verificar], [salida, estado, tabla], concurrency_limit=1, api_visibility="private")
        # Cada ejemplo reinicia el umbral y desactiva expresamente la verificación.
        ejemplos = [[str(CARPETA / e["archivo"]), config["confianza"], False]
                    for e in config["ejemplos"]]
        gr.Examples(examples=ejemplos, inputs=[entrada, umbral, verificar], outputs=[salida, estado, tabla],
                    fn=detectar, run_on_click=True, cache_examples=False, preload=False,
                    example_labels=[e["titulo"] for e in config["ejemplos"]], label="Ejemplos de detección")
        gr.Markdown(f"**Proyecto académico** · El detector YOLO original se evaluó con "
                    f"{config['imagenes_test']} imágenes de test y obtuvo una mAP50–95 de {config['map_test']:.3f}. "
                    "Esta métrica no corresponde al verificador híbrido. Una imagen sin cajas también puede contener un incendio. "
                    "[Notebook de referencia de YOLO](https://github.com/Ancorpais/CV_ProyectoFinal/blob/4eb78d4f7556001cf6487d7512794e64a0d86198/Deteccion_fuego_y_humo.ipynb) · "
                    "[Notebook actualizado en main](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/Deteccion_fuego_y_humo.ipynb)")
    return demo


if __name__ == "__main__":
    # Servimos la aplicación en la interfaz que corresponde al entorno de ejecución.
    servidor = "0.0.0.0" if os.getenv("SPACE_ID") else os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    crear_demo().queue().launch(server_name=servidor, share=False, footer_links=[],
        theme=gr.themes.Soft(primary_hue="orange", secondary_hue="slate", font=["Source Sans 3", "Arial", "sans-serif"]),
        css=".gradio-container {max-width:1120px !important; margin:auto} h1 {letter-spacing:-.035em}")
