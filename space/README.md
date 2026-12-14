---
title: Detección de fuego y humo
emoji: 🔥
colorFrom: yellow
colorTo: blue
sdk: static
app_file: index.html
pinned: false
short_description: YOLO11 detecta fuego y humo. Florence-2 describe la escena.
models:
  - onnx-community/Florence-2-base-ft
  - Xenova/opus-mt-en-es
  - Xenova/clip-vit-base-patch32
---

# Detección de fuego y humo

Elige **Ejemplo de fuego** o **Ejemplo de humo** para ver las cajas de YOLO11s. Con **Subir una fotografía** puedes probar tu propia imagen. Ajusta la confianza y pulsa **Detectar fuego y humo**. Incluimos **Humo lejano** para mostrar una omisión real con el umbral inicial de 0,10. [Notebook ejecutado](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/Deteccion_fuego_y_humo_ejecucion.ipynb)

Con **Describir con Florence** obtenemos una descripción de la foto en español y podemos desplegar el original en inglés. En la primera consulta descargamos los pesos de Florence y Marian en el navegador. La descripción puede omitir el humo. [Florence-2](https://huggingface.co/onnx-community/Florence-2-base-ft) · [Traductor](https://huggingface.co/Xenova/opus-mt-en-es)

## Detectores

- **YOLO11s a 512 píxeles** es el detector principal. Medimos una mAP50–95 de 0,1130 en 413 fotos. A confianza 0,10 localizamos 130 de 261 objetos de fuego y 101 de 305 de humo. [Pesos PyTorch](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/yolo11s_512.pt) · [Modelo ONNX](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/yolo11s_512.onnx)
- **YOLO11s con CLIP** revisa las cajas de fuego y de humo del mismo detector. Selecciona una foto y alterna con **YOLO11s sin filtro**, la opción inicial. La imagen se conserva y las cajas se recalculan. Para reproducir la comparación, en el modo CLIP usamos propuestas desde 0,05 y umbrales fijos de puntuación combinada de 0,1996 para fuego y 0,1252 para humo. En el test de 413 fotos con PyTorch evitamos 66 cajas falsas de humo y perdimos siete aciertos de humo. En el navegador usamos un encoder visual cuantizado. [Resultados por clase](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/resultados/clip_yolo11s/metricas.csv)
- **YOLO11n con filtro de humo (CLIP)** activa otro detector, el YOLO11n reentrenado con su propio verificador. En 739 fotos externas sin humo, al activar el filtro de ese detector redujimos las falsas alarmas de 275 a 107. En 415 fotos con humo, los avisos correctos bajaron de 210 a 163. [Pesos YOLO11n](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/yolo11n_512.pt) · [Verificador](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/verificador_yolo11n.json) · [Resultados](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/resultados/reevaluacion_2026-12-10/README.md)

Ejecutamos los modelos con Gradio Lite en el dispositivo del visitante. Conservamos las versiones y huellas de los pesos en el manifiesto y el código de reproducción en GitHub. [Manifiesto](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/modelos.json) · [Proyecto](https://github.com/Ancorpais/CV_ProyectoFinal) · [Licencia de Gradio Lite](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/gradio-lite/LICENSE)

Al probar **Ejemplo de humo** con YOLO11s sin filtro obtuvimos dos cajas de humo en Python y en Chrome. Al activar **YOLO11s con CLIP** obtuvimos dos en Python y tres en Chrome. Para interpretar las métricas del notebook usamos la ejecución de PyTorch. En **Ejemplo de fuego**, ambos entornos dibujaron dos cajas de fuego y una de humo sin filtro y tres cajas de fuego con CLIP.

## Ejemplos y atribución

El botón **Ejemplo de humo** muestra una imagen externa de Pyro-SDIS v2.0 de Pyronear y sus colaboradores, publicada bajo Apache 2.0. Usamos `biobio_florida-180_2025-06-09T15-46-41` de la partición de evaluación B y ajustamos su tamaño a 640 píxeles de lado largo. Elegimos esta foto para ilustrar una detección que coincide con la anotación. [Revisión del conjunto de datos](https://huggingface.co/datasets/pyronear/pyro-sdis/tree/49a954494814a7a0c48d46831fb106123ee520dd)

Tomamos las fotografías originales de fuego y de humo lejano del test definitivo del experimento. El ejemplo de fuego procede del test de la colección entregada, cuyo YAML identifica **fire v8** de *custom* en Roboflow Universe bajo CC BY 4.0. El ejemplo de humo corresponde a una cámara de SDIS 07 de la colección local. El proyecto Pyro‑SDIS de Pyronear y sus colaboradores documenta esa red y la publicación de sus imágenes bajo Apache 2.0. Conservamos los nombres y grupos de origen en `config.json`. Ajustamos el tamaño de presentación y dibujamos las predicciones al ejecutar el modelo. [Roboflow fire v8](https://universe.roboflow.com/custom-thxhn/fire-wrpgm/dataset/8) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis)

Utilizamos la implementación y los pesos base de Ultralytics YOLO11. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Licencia de Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
