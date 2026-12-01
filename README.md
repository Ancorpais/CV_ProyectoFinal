# Detección de fuego y humo con YOLO11

Proyecto final de visión por computador. Entrenamos un detector de dos clases sobre fotografías y secuencias de cámara. Podemos probar dos imágenes en la demo y consultar en el notebook las anotaciones, las cuatro configuraciones de entrenamiento y los errores del modelo. [Probar la demo de Gradio](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal) · [Abrir el notebook ejecutado](Deteccion_fuego_y_humo.ipynb)

## Resultado de la ejecución entregada

En 413 imágenes reservadas obtenemos **mAP50 0.225** y **mAP50–95 0.087**. Con el umbral 0.10 recuperamos el 46.4% de las cajas de fuego y el 28.2% de las de humo. Contamos 207 aciertos, 591 falsas detecciones y 359 objetos omitidos. En 39 de las 98 fotografías de fondo emitimos alguna caja. Estos resultados sitúan el modelo como prototipo de revisión visual. [Resumen del experimento](resultados/resumen.json)

## Qué podemos comprobar

| Pregunta | Evidencia |
| --- | --- |
| ¿Qué imágenes aceptamos o descartamos? | [Auditoría por nombre de archivo](resultados/auditoria.csv) |
| ¿Qué imágenes y escenas usamos en cada partición? | [Manifiesto con identificadores, grupos y SHA-256](resultados/particiones.csv) |
| ¿Qué combinación funcionó mejor y cómo evolucionó? | [Ensayos de Optuna](resultados/optuna.csv) · [Historial por época](resultados/historial.csv) |
| ¿Cómo elegimos la confianza mínima? | [Barrido de umbrales en validación](resultados/umbrales_validacion.csv) |
| ¿Cómo generaliza el detector? | [AP por clase y partición](resultados/ap_por_particion.csv) · [Métricas a umbral fijo](resultados/metricas_umbral_fijo.csv) · [Intervalos por grupo](resultados/incertidumbre_test.csv) |
| ¿Dónde se equivoca? | [Recuento por imagen y clase en test](resultados/errores_test.csv) · [Sensibilidad por tamaño](resultados/sensibilidad_por_tamano.csv) · [Ejemplos visuales del notebook](Deteccion_fuego_y_humo.ipynb) |

## Preparar el entorno con uv

Usamos uv desde la raíz del proyecto. El siguiente comando prepara Python 3.11.15, crea el entorno local `.venv` e instala las versiones de `uv.lock`, incluidas las herramientas de Jupyter y Optuna del grupo `entreno`. [Instalación de uv](https://docs.astral.sh/uv/getting-started/installation/) · [Dependencias del proyecto](pyproject.toml) · [Bloqueo de versiones](uv.lock)

```console
uv sync --locked
```

En Windows x64 usamos PyTorch 2.12.1 y torchvision 0.27.1 con CUDA 13.2, las compilaciones del entrenamiento original. En Linux instalamos las compilaciones de CPU que utiliza el Space. La demo hace la inferencia en CPU en ambas plataformas. [Índices de PyTorch con uv](https://docs.astral.sh/uv/guides/integration/pytorch/)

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

## Código y pesos del modelo

Preparamos el notebook, los módulos, el manifiesto `pyproject.toml`, el bloqueo `uv.lock` y los resultados para GitHub. Para el Space de Gradio usamos el contenido de `space/`, incluidos los pesos. Su `requirements.txt` localiza las ruedas oficiales de torch y torchvision y carga las versiones de inferencia exportadas desde el bloqueo. Cuando cambiamos las dependencias, actualizamos el bloqueo y regeneramos esa exportación desde la raíz.

```console
uv lock
uv export --locked --no-default-groups --no-emit-project --no-hashes --no-annotate --output-file space/requirements-uv.txt
```

En GitHub podemos revisar el código y todas las salidas del notebook. En Hugging Face podemos probar el detector y descargar la misma versión de los pesos que usamos en la demo. [Repositorio de código](https://github.com/Ancorpais/CV_ProyectoFinal) · [Pesos entrenados](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/modelo.pt)

## Datos y atribución

Partimos de *IA_entreno_fuegoHumo_YOLO.ipynb* y de la carpeta de imágenes proporcionada para el proyecto. La colección local incorpora la exportación **fire v8** de *custom* y secuencias adicionales identificadas por cámara o vídeo. El README de la exportación atribuye CC BY 4.0 a ese subconjunto de Roboflow. Documentamos en el notebook la selección, las transformaciones y las limitaciones de procedencia. En los CSV guardamos rutas relativas para poder contrastarlas con los originales. [Exportación fire v8](https://universe.roboflow.com/custom-thxhn/fire-wrpgm/dataset/8) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Utilizamos Ultralytics YOLO11, Optuna y Gradio. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Licencia de Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) · [Optuna](https://optuna.org/) · [Gradio en Spaces](https://huggingface.co/docs/hub/spaces-sdks-gradio)
