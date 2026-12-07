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

Subimos una fotografía o elegimos uno de los ejemplos. YOLO11n devuelve una caja por detección, su clase y su confianza. Podemos variar el umbral y consultar las coordenadas en píxeles sobre la imagen original. En el notebook mostramos cómo elegimos el umbral en validación y qué errores encontramos en test. [Abrir el notebook ejecutado en GitHub](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/Deteccion_fuego_y_humo.ipynb)

## Modelo

Para describir la foto que estamos viendo, pulsamos **Describir con Florence**. Leemos la traducción en español y podemos desplegar el original en inglés. La primera consulta descarga unos 350 MB de modelos. Usamos Florence-2-base-ft sobre los píxeles de la fotografía y Marian para traducir el texto. En los ejemplos observamos que Florence puede describir el paisaje y omitir el humo. [Florence-2 de Microsoft](https://huggingface.co/microsoft/Florence-2-base-ft) · [Pesos web de Florence](https://huggingface.co/onnx-community/Florence-2-base-ft) · [Traductor inglés-español](https://huggingface.co/Xenova/opus-mt-en-es)

Entrenamos YOLO11n a partir de los pesos COCO y ajustamos dos clases, fuego y humo. Reservamos grupos completos de escenas para test. En `config.json` guardamos el umbral, la resolución, el número de imágenes de prueba, la mAP50–95 y la huella SHA-256 de los pesos.

En el Space usamos Gradio Lite y ejecutamos en el navegador la exportación ONNX de los pesos entrenados. La primera visita descarga la interfaz y el modelo. Podemos elegir uno de los dos ejemplos, subir una foto y ajustar la confianza mínima. [Gradio Lite](https://huggingface.co/blog/gradio-lite) · [Pesos PyTorch](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/modelo.pt) · [Exportación ONNX](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/modelo.onnx)

Desde la raíz de la copia de GitHub podemos abrir la versión de escritorio con `uv run --locked python space/app.py` después de descargar `modelo.pt`. En el README del proyecto explicamos cómo reproducir también la exportación y la página del navegador. [Instrucciones del proyecto](https://github.com/Ancorpais/CV_ProyectoFinal#probar-el-modelo-en-local)

Servimos desde este repositorio los archivos estáticos que genera `preparar_lite.py`. Incluimos la distribución de Gradio Lite 5.45.0 con su licencia y fijamos cuatro dependencias al arrancar su entorno de navegador. [Licencia de Gradio Lite](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/gradio-lite/LICENSE)

Usamos esta demostración para examinar fotografías individuales. Podemos obtener falsas alarmas y omitir objetos pequeños. El conjunto de prueba carece de una medición continua por incidente o por hora de vigilancia. En el proyecto guardamos los recuentos por clase en `resultados/metricas_umbral_fijo.csv`.

Con **Verificar el humo** revisamos cada caja de humo con medidas de visión clásica y con CLIP, y descartamos las que se parecen más a una nube, a la niebla o a un objeto de la cámara. Ajustamos el verificador con falsas alarmas reales de [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis) (Apache 2.0). La primera vez descargamos unos 64 MB: la parte visual de CLIP cuantizada a 4 bits y los vectores de las frases ya calculados. [CLIP para el navegador](https://huggingface.co/Xenova/clip-vit-base-patch32)

## Ejemplos y atribución

Tomamos las dos fotografías del test definitivo del experimento. El ejemplo de fuego procede del test de la colección entregada, cuyo YAML identifica **fire v8** de *custom* en Roboflow Universe bajo CC BY 4.0. El ejemplo de humo corresponde a una cámara de SDIS 07 de la colección local. El proyecto Pyro‑SDIS de Pyronear y sus colaboradores documenta esa red y la publicación de sus imágenes bajo Apache 2.0. Conservamos los nombres y grupos de origen en `config.json`. Ajustamos el tamaño de presentación y dibujamos las predicciones al ejecutar el modelo. [Roboflow fire v8](https://universe.roboflow.com/custom-thxhn/fire-wrpgm/dataset/8) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis)

Utilizamos la implementación y los pesos base de Ultralytics YOLO11. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Licencia de Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
