# Detección de fuego y humo con YOLO11

Proyecto final de visión por computador. Entrenamos un detector de dos clases sobre fotografías y secuencias de cámara. Podemos probar dos imágenes en la demo y consultar en el notebook las anotaciones, las cuatro configuraciones de entrenamiento y los errores del modelo. [Abrir la demo pública de la primera entrega](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal) · [Abrir el notebook ejecutado de esta versión](Deteccion_fuego_y_humo.ipynb)

## Resultado de la ejecución entregada

En 413 imágenes reservadas obtenemos **mAP50 0.225** y **mAP50–95 0.087**. Con el umbral 0.10 recuperamos el 46.4% de las cajas de fuego y el 28.2% de las de humo. Contamos 207 aciertos, 591 falsas detecciones y 359 objetos omitidos. En 39 de las 98 fotografías de fondo emitimos alguna caja. Estos resultados sitúan el modelo como prototipo de revisión visual. [Resumen del experimento](resultados/resumen.json)

## Qué podemos comprobar

| Pregunta | Evidencia |
| --- | --- |
| ¿Qué imágenes aceptamos o descartamos? | [Auditoría por nombre de archivo](resultados/auditoria.csv) |
| ¿Qué imágenes y escenas usamos en cada partición? | [Manifiesto con identificadores, grupos y SHA-256](resultados/particiones.csv) |
| ¿Qué combinación funcionó mejor y cómo evolucionó? | [Ensayos de Optuna](resultados/optuna.csv) · [Historial por época](resultados/historial.csv) |
| ¿Qué ocurre al pasar de 36 a 100 épocas máximas? | [Parada temprana y mejores pesos en validación](resultados/comparacion_parada.csv) |
| ¿Cómo elegimos la confianza mínima? | [Barrido de umbrales en validación](resultados/umbrales_validacion.csv) |
| ¿Cómo generaliza el detector? | [AP por clase y partición](resultados/ap_por_particion.csv) · [Métricas a umbral fijo](resultados/metricas_umbral_fijo.csv) · [Intervalos por grupo](resultados/incertidumbre_test.csv) |
| ¿Dónde se equivoca? | [Recuento por imagen y clase en test](resultados/errores_test.csv) · [Sensibilidad por tamaño](resultados/sensibilidad_por_tamano.csv) · [Ejemplos visuales del notebook](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/Deteccion_fuego_y_humo.ipynb) |
| ¿Qué detalles de la escena describe Florence? | [Descripciones del notebook ejecutado](https://github.com/Ancorpais/CV_ProyectoFinal/blob/main/Deteccion_fuego_y_humo.ipynb) · [Código de Florence en Python](space/florence.py) |

## Efecto del máximo de épocas

Comparamos un máximo de 36 y 100 épocas con paciencia 10. En el control completamos 36 y alcanzamos el pico en la época 32. En el ajuste ampliado completamos 39 y alcanzamos el pico en la 29. Al evaluar los mejores pesos en validación obtenemos una mAP50–95 de 0.1215 y 0.1098, respectivamente. En el ajuste de 100 ganamos 1.52 puntos de sensibilidad y perdemos 2.69 puntos de precisión. Volvemos a elegir los pesos de la época 32 del control y reproducimos la mAP50–95 de 0.0872 de la primera entrega en las mismas 413 imágenes de test. [Comparación de entrenamientos](resultados/comparacion_parada.csv) · [AP por partición](resultados/ap_por_particion.csv)

## Describir una fotografía con Florence-2

Elegimos **Ejemplo de fuego**, **Ejemplo de humo** o **Subir una fotografía** en el Space. Al pulsar **Describir con Florence**, obtenemos una descripción en español y podemos desplegar el texto original en inglés. En la primera consulta descargamos unos 350 MB de modelos al navegador. Si cambiamos la foto, podemos generar una nueva descripción. El control **Confianza mínima** afecta a las cajas de YOLO. [Probar en Gradio](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal)

Usamos Florence-2-base-ft de Microsoft con la tarea `<DETAILED_CAPTION>` sobre la foto original. Traducimos su salida con el modelo inglés-español de Helsinki-NLP. En el notebook y en Gradio local usamos PyTorch. En el Space usamos versiones ONNX cuantizadas con Transformers.js y procesamos las fotografías en el dispositivo del visitante. La menor precisión numérica puede cambiar la redacción. [Florence-2](https://huggingface.co/microsoft/Florence-2-base-ft) · [Florence para Transformers](https://huggingface.co/florence-community/Florence-2-base-ft) · [Florence para el navegador](https://huggingface.co/onnx-community/Florence-2-base-ft) · [Marian inglés-español](https://huggingface.co/Helsinki-NLP/opus-mt-en-es) · [Marian para el navegador](https://huggingface.co/Xenova/opus-mt-en-es)

En las dos fotos del notebook, Florence describe una pantalla y una escena con una torre. Observamos que omite las llamas y el humo, aunque YOLO marca cajas en esas imágenes. Evaluamos esta ampliación de forma cualitativa con los ejemplos y conservamos las métricas de detección de YOLO para la localización de objetos.

## Distinguir el humo de las nubes y la niebla

Para la detección temprana importa sobre todo no confundir el humo con nubes o niebla. Medimos estas falsas alarmas con **Pyro-SDIS v2.0** (Pyronear, Apache 2.0), que incluye 1.634 falsas alarmas reales de cámaras forestales; excluimos lo que ya estaba en nuestra colección y repartimos las cámaras en una mitad para ajustar y otra para medir. Con el umbral de la demo, YOLO da alguna caja de humo en el 48,0 % de esas imágenes. Un verificador que combina medidas de visión clásica (tamaño, horizonte, contraste, bordes, color y canal oscuro) con CLIP sobre el recorte de cada caja reduce las falsas alarmas en cámaras no vistas: con el 50 % de avisos en fotos con humo, del 31,9 % al 19,5 %. En la demo se activa con la casilla **Verificar el humo**. Quitar la neblina antes de detectar no ayudó. Todo está en la sección 13 del notebook, junto con una celda pendiente que reentrena con estas falsas alarmas como fondos. [Conjunto externo](externo.py) · [Verificador](space/verificacion.py) · [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis)

## Preparar el entorno con uv

Usamos uv desde la raíz del proyecto. El siguiente comando prepara Python 3.11.15, crea el entorno local `.venv` e instala las versiones de `uv.lock`, incluidas las herramientas de Jupyter y Optuna del grupo `entreno`. [Instalación de uv](https://docs.astral.sh/uv/getting-started/installation/) · [Dependencias del proyecto](pyproject.toml) · [Bloqueo de versiones](uv.lock)

```console
uv sync --locked
```

En Windows x64 usamos PyTorch 2.12.1 y torchvision 0.27.1 con CUDA 13.2, las compilaciones del entrenamiento original. En Linux instalamos las compilaciones de CPU. La demo local hace la inferencia en CPU en ambas plataformas. En el Space ejecutamos el modelo exportado dentro del navegador. [Índices de PyTorch con uv](https://docs.astral.sh/uv/guides/integration/pytorch/)

Para explorar las salidas guardadas abrimos JupyterLab. Para usar la celda **«Probamos otra fotografía sin repetir el entrenamiento»** en una copia de GitHub, descargamos primero los pesos como indicamos en [Probar el modelo en local](#probar-el-modelo-en-local).

```console
uv run --locked jupyter lab Deteccion_fuego_y_humo.ipynb
```

## Repetir el entrenamiento

Colocamos la carpeta local `datasets` junto al notebook o indicamos su ubicación mediante `FUEGO_DATOS`. Dentro esperamos `data.yaml` y las carpetas `train`, `valid` y `test`, cada una con `images` y `labels`. Para reproducir las cifras usamos la colección local completa que identifica el manifiesto. Registramos el kernel dentro del entorno del proyecto y ejecutamos todas las celdas desde la raíz.

```console
uv run --locked python -m ipykernel install --sys-prefix --name fuego-humo --display-name "Fuego y humo (uv)"
uv run --locked python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=fuego-humo --ExecutePreprocessor.timeout=-1 Deteccion_fuego_y_humo.ipynb
```

Descargamos los pesos base oficiales de YOLO11n en la primera ejecución y comprobamos su SHA-256. Conservamos los datos originales y escribimos copias preparadas, checkpoints y registros en `.trabajo/`. Cada nueva ejecución crea una carpeta de entrenamiento y actualiza los CSV de `resultados/` y los pesos de `space/`. [Preparación de datos](preparacion.py) · [Cálculo de aciertos, omisiones y falsas alarmas](evaluacion.py)

## Probar el modelo en local

Si clonamos el código desde GitHub, descargamos los pesos entrenados en `space/modelo.pt` desde el Space público. El ZIP de entrega ya incluye ese archivo.

```console
uv run --locked hf download Ancorpais/CV_ProyectoFinal modelo.pt --repo-type space --local-dir space
```

Arrancamos Gradio desde la raíz del proyecto. La demo lee los pesos, la configuración y las dos fotografías de ejemplo de la carpeta `space/`. [Aplicación Gradio](space/app.py) · [Configuración de inferencia](space/config.json)

```console
uv run --locked python space/app.py
```

Abrimos la dirección local que muestra Gradio. Podemos probar la primera fotografía con el umbral elegido y después moverlo para observar qué cajas aparecen o desaparecen.

Al pedir la primera descripción local descargamos aproximadamente 780 MB de pesos de Florence y Marian. Reutilizamos los archivos en `.trabajo/florence-hf/hub` o en la caché indicada por `HF_HOME` o `HF_HUB_CACHE`.

## Reproducir la versión del Space

En el Space público usamos Gradio Lite. El navegador descarga el detector y procesa allí la fotografía. Para reproducir esta versión partimos de `space/modelo.pt`, comprobamos su huella y exportamos los pesos en precisión de 32 bits con la supresión de cajas repetidas que usamos al predecir. Usamos el grupo de dependencias `exportacion` del proyecto. [Exportación del detector](exportar_modelo_web.py) · [Interfaz de Gradio Lite](space/app_navegador.py)

```console
uv run --locked --group exportacion python exportar_modelo_web.py
uv run --locked python space/preparar_lite.py
uv run --locked python -m http.server 8000 --bind 127.0.0.1 --directory space/sitio
```

Abrimos `http://127.0.0.1:8000`. La preparación verifica la distribución de Gradio Lite 5.45.0 y fija las dependencias que necesita su versión de Python en el navegador. El botón **Detectar fuego y humo** vuelve a calcular las cajas para el umbral seleccionado. [Preparación de la página](space/preparar_lite.py) · [Gradio Lite](https://huggingface.co/blog/gradio-lite)

## Código y pesos del modelo

En GitHub incluimos el notebook ejecutado, los módulos, `pyproject.toml`, `uv.lock`, los resultados y el código de las dos interfaces. En Hugging Face guardamos los pesos de PyTorch y su exportación ONNX. Para la aplicación Python también conservamos en `space/requirements-uv.txt` las versiones de inferencia exportadas del bloqueo, que actualizamos desde la raíz cuando cambian las dependencias.

```console
uv lock
uv export --locked --no-default-groups --no-emit-project --no-hashes --no-annotate --output-file space/requirements-uv.txt
```

En GitHub podemos revisar el código y todas las salidas del notebook. En Hugging Face podemos probar el detector y descargar la misma versión de los pesos que usamos en la demo. [Repositorio de código](https://github.com/Ancorpais/CV_ProyectoFinal) · [Pesos entrenados](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/modelo.pt)

## Datos y atribución

Partimos de *IA_entreno_fuegoHumo_YOLO.ipynb* y de la carpeta de imágenes proporcionada para el proyecto. La colección local incorpora la exportación **fire v8** de *custom* y secuencias adicionales identificadas por cámara o vídeo. El README de la exportación atribuye CC BY 4.0 a ese subconjunto de Roboflow. Documentamos en el notebook la selección, las transformaciones y las limitaciones de procedencia. En los CSV guardamos rutas relativas para poder contrastarlas con los originales. [Exportación fire v8](https://universe.roboflow.com/custom-thxhn/fire-wrpgm/dataset/8) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Utilizamos Ultralytics YOLO11, Optuna y Gradio. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Licencia de Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) · [Optuna](https://optuna.org/) · [Gradio en Spaces](https://huggingface.co/docs/hub/spaces-sdks-gradio)
