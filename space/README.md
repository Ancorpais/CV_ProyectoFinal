---
title: Detección de fuego y humo
emoji: 🔥
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Proyecto final de la asignatura CV del máster de IA Avanzada
---

# Detección de fuego y humo

Subimos una fotografía o elegimos uno de los ejemplos. YOLO11n devuelve una caja por detección, su clase y su confianza. Podemos variar el umbral y consultar las coordenadas en píxeles sobre la imagen original. En el notebook mostramos cómo elegimos el umbral en validación y qué errores encontramos en test. [Abrir el notebook ejecutado en GitHub](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/Deteccion_fuego_y_humo.ipynb)

## Modelo

Entrenamos YOLO11n a partir de los pesos COCO y ajustamos dos clases, fuego y humo. Reservamos grupos completos de escenas para test. En `config.json` guardamos el umbral, la resolución, el número de imágenes de prueba, la mAP50–95 y la huella SHA-256 de los pesos. Ejecutamos la inferencia en CPU.

Desde la raíz del proyecto completo abrimos esta demo con `uv run --locked python space/app.py`. Para el Space exportamos las dependencias de inferencia de `uv.lock` a `requirements-uv.txt`, que se carga desde `requirements.txt`.

Usamos esta demostración para examinar fotografías individuales. Podemos obtener falsas alarmas y omitir objetos pequeños. El conjunto de prueba carece de una medición continua por incidente o por hora de vigilancia. En el proyecto guardamos los recuentos por clase en `resultados/metricas_umbral_fijo.csv`.

## Ejemplos y atribución

Tomamos las dos fotografías del test definitivo del experimento. El ejemplo de fuego procede del test de la colección entregada, cuyo YAML identifica **fire v8** de *custom* en Roboflow Universe bajo CC BY 4.0. El ejemplo de humo corresponde a una cámara de SDIS 07 de la colección local. El proyecto Pyro‑SDIS de Pyronear y sus colaboradores documenta esa red y la publicación de sus imágenes bajo Apache 2.0. Conservamos los nombres y grupos de origen en `config.json`. Ajustamos el tamaño de presentación y dibujamos las predicciones al ejecutar el modelo. [Roboflow fire v8](https://universe.roboflow.com/custom-thxhn/fire-wrpgm/dataset/8) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis)

Utilizamos la implementación y los pesos base de Ultralytics YOLO11. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Licencia de Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
