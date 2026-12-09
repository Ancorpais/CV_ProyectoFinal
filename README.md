# Detección de fuego y humo con YOLO11

Proyecto final de visión por computador de Natividad Gutiérrez Sánchez y Ancor Pais Tosco. Entrenamos un detector de dos clases (fuego y humo) a partir de YOLO11n y estudiamos sus errores en fotografías y fotogramas de cámaras forestales. Añadimos una verificación opcional de humo mediante visión clásica y CLIP, y una descripción independiente de la escena con Florence-2 y traducción al español.

[Abrir la demo pública de referencia](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal) · [Notebook del proyecto](Deteccion_fuego_y_humo.ipynb) · [Resultados de la entrega](resultados/resumen.json)

> **Estado de esta revisión.** Conservamos los pesos, los parámetros aprendidos y los resultados históricos de la entrega y del PR. Las correcciones de código no constituyen una nueva evaluación neuronal. Queda pendiente ejecutar el flujo completo revisado con el dataset y los pesos reales, comprobar su equivalencia local/navegador y desplegar esta versión en el Space. El enlace público identifica el despliegue de referencia, no garantiza que contenga estos cambios.
>
> **Alcance:** prototipo académico de apoyo a la revisión humana de fotografías. Puede producir falsas alarmas y omitir fuego o humo; una imagen sin detecciones no descarta un incendio. No está validado para emitir alarmas autónomas ni para vigilancia continua.

## Arquitectura y funcionamiento

| Componente | Responsabilidad | Implementación |
| --- | --- | --- |
| YOLO11n | Detectar cajas de fuego y humo con clase, confianza y coordenadas. | [Aplicación local](space/app.py) · [Aplicación web](space/app_navegador.py) |
| Visión clásica + CLIP | Calcular características de las cajas candidatas de humo y puntuaciones relativas a frases de humo, nubes, niebla y otros elementos. | [Verificación](space/verificacion.py) · [CLIP web](space/clip_web.mjs) · [Embeddings de texto](space/clip_frases.json) |
| Regresión logística | Combinar las 19 características estandarizadas y decidir qué cajas de humo conservar. | [Parámetros entrenados](space/verificador.json) |
| Florence-2 + Marian | Describir la fotografía original y traducir del inglés al español, sin utilizar las cajas de YOLO. | [Florence local](space/florence.py) · [Florence web](space/florence_web.mjs) |

YOLO procesa una copia RGB de hasta 640 píxeles de lado largo y utiliza una resolución de inferencia de 512 píxeles. La aplicación conserva las coordenadas sobre la imagen original orientada mediante EXIF. La confianza inicial es 0,10 y la IoU de NMS es 0,70. Estos parámetros y la huella SHA-256 de los pesos de la entrega se registran en [config.json](space/config.json).

El verificador solo actúa sobre las cajas de humo ya propuestas por YOLO; no crea detecciones nuevas ni modifica las de fuego. Florence-2 genera texto, pero no confirma ni rechaza las detecciones.

## Resultado de la ejecución entregada

Las cifras siguientes corresponden a **YOLO sin verificación adicional**, en la ejecución registrada en los CSV y el notebook. No son resultados de un nuevo entrenamiento.

| Partición | Imágenes | Grupos de escenas | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Entrenamiento | 2.051 | 562 | 0,581 | 0,316 |
| Validación | 388 | 122 | 0,262 | 0,122 |
| Test | 413 | 138 | 0,225 | 0,087 |

En test, con confianza 0,10 y emparejamiento uno a uno por clase e IoU de al menos 0,50:

| Clase | VP | FP | FN | Precisión | Sensibilidad | Intervalo orientativo del 95 % de sensibilidad |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Fuego | 121 | 320 | 140 | 27,4 % | 46,4 % | 38,3–53,7 % |
| Humo | 86 | 271 | 219 | 24,1 % | 28,2 % | 16,7–34,6 % |
| Total micro | 207 | 591 | 359 | 25,9 % | 36,6 % | — |

AP mide la calidad de detección a lo largo de la curva precisión–sensibilidad; mAP50–95 promedia distintas exigencias de IoU y ambas clases. No debe interpretarse como porcentaje de fotografías correctamente clasificadas. Los intervalos se estimaron remuestreando grupos completos de escenas.

### Avisos por fotografía

Una fotografía es positiva si tiene al menos una anotación de fuego o humo; el detector genera un aviso si emite alguna caja. Esta definición no exige que la caja localice el objeto correctamente.

| Anotación de la foto | Con caja de YOLO | Sin caja de YOLO |
| --- | ---: | ---: |
| Fuego o humo | 231 | 84 |
| Solo fondo | 39 | 59 |

Enviaríamos a revisión 270 de las 413 fotos. La sensibilidad de aviso por imagen es 73,3 % (231/315), pero en 89 de las 231 fotos positivas señaladas ninguna caja acierta a la vez clase y posición. El 39,8 % de los fondos recibe algún aviso (39/98). Estas tasas dependen de la composición del test y no miden falsas alarmas por hora.

La caída de mAP entre entrenamiento y test, el bajo recall de humo y la concentración del test en pocas ubicaciones limitan la generalización. Una cámara (`sdis-07_marguerite`) aporta 209 de las 413 fotos de test y 83 de sus 98 fondos.

## Qué podemos comprobar

| Pregunta | Evidencia |
| --- | --- |
| ¿Qué imágenes aceptamos o descartamos? | [Auditoría por nombre de archivo](resultados/auditoria.csv) |
| ¿Qué imágenes y escenas usamos en cada partición? | [Manifiesto con identificadores, grupos y SHA-256](resultados/particiones.csv) |
| ¿Qué combinación funcionó mejor y cómo evolucionó? | [Ensayos de Optuna](resultados/optuna.csv) · [Historial por época](resultados/historial.csv) |
| ¿Qué ocurre al pasar de 36 a 100 épocas máximas? | [Parada temprana y mejores pesos en validación](resultados/comparacion_parada.csv) |
| ¿Cómo elegimos la confianza mínima? | [Barrido de umbrales en validación](resultados/umbrales_validacion.csv) |
| ¿Cómo generaliza el detector? | [AP por clase y partición](resultados/ap_por_particion.csv) · [Métricas a umbral fijo](resultados/metricas_umbral_fijo.csv) · [Intervalos por grupo](resultados/incertidumbre_test.csv) |
| ¿Dónde se equivoca? | [Recuento por imagen y clase](resultados/errores_test.csv) · [Sensibilidad por tamaño](resultados/sensibilidad_por_tamano.csv) · [Notebook, secciones 9–11](Deteccion_fuego_y_humo.ipynb) |
| ¿Qué aporta el verificador? | [Evaluación externa histórica](resultados/verificacion_externa.csv) · [Notebook, sección 13](Deteccion_fuego_y_humo.ipynb) |
| ¿Qué detalles de la escena describe Florence? | [Notebook, sección de Florence-2](Deteccion_fuego_y_humo.ipynb) · [Código Python](space/florence.py) |
| ¿Qué formatos de imagen podemos leer? | [Pruebas de formatos](pruebas_formatos/README.md) · [Resultados locales históricos](pruebas_formatos/resultados_local.csv) · [Lectura en navegador histórica](pruebas_formatos/resultados_navegador.csv) |

## Efecto del máximo de épocas y ajuste de hiperparámetros

Tras cuatro ensayos de seis épocas con Optuna, elegimos `lr0 ≈ 0,000254` y `mosaic=0` por mAP50–95 de validación. El ganador está cerca del límite inferior de la búsqueda. Cuatro ensayos no permiten afirmar que la configuración sea óptima.

| Máximo de épocas | Épocas completadas | Mejor época | mAP50–95 de best.pt en validación |
| ---: | ---: | ---: | ---: |
| 6 | 6 | 6 | 0,0703 |
| 36 | 36 | 32 | 0,1215 |
| 100 | 39 | 29 | 0,1098 |

Con paciencia 10, el último ajuste termina por parada temprana. Frente al control de 36 épocas, gana 1,52 puntos porcentuales de sensibilidad y pierde 2,69 de precisión en validación. Al cambiar el máximo también cambia el calendario de aprendizaje, por lo que la comparación no aísla el efecto del número de épocas.

Elegimos los pesos de la época 32 del ajuste de 36 épocas. La ejecución registrada reproduce la mAP50–95 de 0,0872 de la primera entrega sobre las mismas 413 fotos de test, que ya habían sido evaluadas. No se trata de un nuevo test ciego. [Comparación de entrenamientos](resultados/comparacion_parada.csv)

## Distinguir el humo de las nubes y la niebla

[Pyro-SDIS v2.0](https://huggingface.co/datasets/pyronear/pyro-sdis) (Pyronear, Apache 2.0) incorpora 1.634 imágenes negativas procedentes de falsas alarmas reales del sistema de cámaras. En la evaluación histórica, tras excluir coincidencias reconocibles por nombre y cámara/día y muestrear imágenes de humo, utilizamos 2.500 fotografías: 900 con humo y 1.600 negativos difíciles.

| Conjunto histórico | Cámaras | Imágenes con humo | Negativos difíciles |
| --- | ---: | ---: | ---: |
| A · Ajuste | 104 | 583 | 903 |
| B · Prueba | 104 | 317 | 697 |

Se ajusta una regresión logística con `StandardScaler` sobre las cajas propuestas por YOLO en A. Las entradas incluyen 15 variables de YOLO y visión clásica (tamaño, horizonte estimado, contraste, bordes, color y canal oscuro, entre otras) y cuatro puntuaciones agrupadas de CLIP. Las nueve frases de CLIP se mantienen congeladas y sus embeddings se reutilizan en ambos entornos. Una caja candidata se etiqueta como humo para el ajuste si su IoU con alguna referencia de humo es al menos 0,30; no es el protocolo de evaluación de cajas del detector original (IoU 0,50).

### Comparación experimental histórica

En B, con candidatos de YOLO desde confianza 0,05, comparamos la tasa de avisos de humo sobre negativos difíciles a distintos objetivos de avisos en imágenes positivas. Los umbrales de estas curvas se eligen descriptivamente sobre B; los empates pueden hacer que la tasa alcanzada difiera del objetivo.

| Método | Falsas alarmas con objetivo 40 % | Objetivo 50 % | Objetivo 60 % | AUC por imagen |
| --- | ---: | ---: | ---: | ---: |
| YOLO, variando el umbral | 25,1 % | 31,9 % | 45,9 % | 0,599 |
| YOLO + visión clásica | 20,8 % | 28,4 % | 38,7 % | 0,635 |
| YOLO + CLIP | 14,1 % | 23,7 % | 36,7 % | 0,652 |
| YOLO + visión clásica + CLIP | 12,1 % | 19,5 % | 36,7 % | 0,663 |

Para el objetivo del 50 %, el híbrido reduce la tasa de falsas alarmas de 31,9 % a 19,5 % (aproximadamente 12,3 puntos porcentuales y 38,7 % de reducción relativa, calculados con las cifras sin redondear).

En una comparación distinta, seleccionamos los umbrales en A y los aplicamos en B, sin volver a elegirlos allí:

| Método | Umbral de la puntuación | Avisos en fotos con humo (B) | Falsas alarmas (B) |
| --- | ---: | ---: | ---: |
| YOLO | 0,10 | 61,51 % (195/317) | 46,48 % (324/697) |
| Verificador clásico + CLIP | 0,0932756 | 56,15 % (178/317) | 32,86 % (229/697) |

Se obtuvieron 95 avisos menos en negativos difíciles y 17 avisos menos en imágenes con humo. El híbrido pierde sensibilidad en este punto de trabajo. Estas cifras no representan una red de cámaras en funcionamiento continuo. El 48,0 % de falsas alarmas citado para YOLO a 0,10 corresponde a A+B, no solo a B.

### Diferencia entre el experimento y la aplicación

El experimento anterior permite candidatos desde confianza YOLO 0,05. La demo, en cambio, aplica primero su selector de confianza (0,10 por defecto) y después el verificador opcional. **No se ha demostrado que la demo reproduzca las tasas anteriores.** El umbral 0,0932756 pertenece a la regresión logística, no al selector de YOLO.

El nuevo notebook incorpora una evaluación al umbral real y un anexo para comprobar los pesos de la entrega sin entrenar de nuevo. Los resultados históricos siguen en [verificacion_externa.csv](resultados/verificacion_externa.csv). No se han recalculado con el código revisado.

La separación A/B evita compartir identificadores de cámara entre ajuste y prueba del verificador; no garantiza independencia respecto al entrenamiento previo de YOLO ni elimina todas las duplicidades perceptuales. La muestra externa revisada puede diferir de la histórica por las validaciones adicionales. Los parámetros no se deben retocar manualmente: si cambia YOLO, CLIP, las frases o las características, hay que volver a ajustar y evaluar el verificador.

Quitar neblina antes de detectar redujo avisos positivos y falsas alarmas y empeoró el AUC histórico (0,634 a 0,614 en A+B). Conservamos el experimento, no ese preprocesamiento en la demo. [Construcción del conjunto externo](externo.py)

## Preparar el entorno con uv

Desde la raíz del proyecto, con [uv instalado](https://docs.astral.sh/uv/getting-started/installation/):

```console
uv sync --locked
```

La versión de Python fijada es 3.11.15 (`.python-version`). `pyproject.toml` selecciona las ruedas de PyTorch 2.12.1 y torchvision 0.27.1 con CUDA 13.2 para Windows x64, y CPU para Linux. El grupo `entreno` se instala por defecto; `exportacion` añade ONNX. La detección YOLO local utiliza CPU; Florence-2 selecciona CUDA si está disponible y el traductor se ejecuta en CPU. [Dependencias](pyproject.toml) · [Bloqueo de versiones](uv.lock) · [Índices PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)

**Pendiente de integrar en las dependencias de entrenamiento:** el PR incorpora lectura Parquet y regresión logística, pero el `pyproject.toml` y `uv.lock` revisados aún no incluyen `pyarrow` ni `scikit-learn`. Antes de ejecutar la sección externa del notebook, el mantenedor debe añadirlos, revisar los cambios del bloqueo y validar el entorno:

```console
uv add --group entreno pyarrow scikit-learn
uv sync --locked
```

Este paso modifica el proyecto y su bloqueo; no es necesario para limitarse a utilizar el detector. Una vez incorporadas y validadas esas dependencias, basta con `uv sync --locked` en nuevas copias. No se han resuelto ni comprobado aquí las versiones nuevas de esas dependencias.

## Probar el modelo en local

Los pesos binarios no se versionan en GitHub. Si no disponemos de `space/modelo.pt` de la entrega, podemos obtenerlo desde el Space de referencia. El ZIP de entrega original puede incluirlo; comprobamos primero que exista.

```console
uv run --locked hf download Ancorpais/CV_ProyectoFinal modelo.pt --repo-type space --local-dir space
```

Antes de cargar el checkpoint, comprobamos que su SHA-256 coincide con `space/config.json` (huella histórica: `2829f4e2f84605703903c9ce4d67b5af996a7c740a02a18e61cdf451237a6376`). Si no coincide, no utilizar ese fichero: recuperar el artefacto de la entrega correspondiente. Solo cargar pesos de procedencia confiable.

```console
uv run --locked python -c "import hashlib,json,pathlib; p=pathlib.Path('space'); h=hashlib.sha256((p/'modelo.pt').read_bytes()).hexdigest(); assert h==json.loads((p/'config.json').read_text(encoding='utf-8'))['sha256'], 'SHA-256 no coincide'; print(h)"
uv run --locked python -m space.app
```

Abrimos la dirección local indicada por Gradio. Elegimos un ejemplo o subimos una fotografía, ajustamos **Confianza mínima** (0,05–0,95) y pulsamos **Detectar fuego y humo**. La tabla muestra clase, confianza de YOLO y coordenadas sobre la fotografía original orientada.

La casilla **Aplicar verificación adicional del humo** está desactivada por defecto. Al activarla, únicamente se verifican las cajas de humo; si no existen, no se carga CLIP. Si la verificación falla, se muestran las cajas originales de YOLO junto con un aviso. Una caja descartada no es una confirmación de nube o niebla; puede contener humo real. La confianza de las cajas conservadas sigue siendo la de YOLO, no la puntuación logística.

Las descargas opcionales de modelos se realizan al primer uso. Los módulos Python consultan `HF_HUB_CACHE` o, en su defecto, `HF_HOME` y la carpeta de caché por defecto `.trabajo/florence-hf/hub`. Los tamaños y tiempos efectivos dependen de las versiones y del entorno; no se garantiza una duración fija.

## Describir una fotografía con Florence-2

Pulsamos **Describir con Florence** para obtener una descripción en español y consultar el original en inglés. Florence-2-base-ft utiliza la tarea `<DETAILED_CAPTION>` sobre la fotografía sin cajas de YOLO; Marian (Helsinki-NLP) traduce el texto. Si falla la traducción, conservamos el original en inglés.

En el notebook y la aplicación local usamos PyTorch. En el navegador utilizamos modelos ONNX cuantizados con Transformers.js; su salida puede variar respecto a la local. La primera descripción necesita descargar varios cientos de MB de pesos si no están en caché.

En las dos fotos de ejemplo, Florence describe una pantalla y una escena con una torre, respectivamente, pero omite las llamas y el humo. Las omisiones aparecen ya en inglés. Esta ampliación se evalúa cualitativamente con dos imágenes, no mediante las métricas de detección de YOLO. No debe utilizarse como confirmación de incendio.

[Florence-2](https://huggingface.co/microsoft/Florence-2-base-ft) · [Florence para Transformers](https://huggingface.co/florence-community/Florence-2-base-ft) · [Florence web](https://huggingface.co/onnx-community/Florence-2-base-ft) · [Marian local](https://huggingface.co/Helsinki-NLP/opus-mt-en-es) · [Marian web](https://huggingface.co/Xenova/opus-mt-en-es)

## Reproducir la versión del Space

El Space de referencia utiliza Gradio Lite 5.45.0. El navegador ejecuta Pyodide, YOLO exportado a ONNX y, opcionalmente, CLIP visual Q4 y Florence/Marian cuantizados. El procesamiento de imágenes se realiza en el dispositivo del visitante; se necesita conectividad para la carga inicial de bibliotecas y pesos externos. La equivalencia numérica y las decisiones del verificador Q4 frente a PyTorch siguen pendientes de validación.

Partimos de `space/modelo.pt` de la entrega, con su huella verificada. La exportación usa resolución 512, lote 1, opset 17, NMS incorporado, confianza mínima 0,05 y un máximo de 300 detecciones. El script comprueba la huella de los pesos y valida la estructura ONNX.

```console
uv run --locked --group exportacion python exportar_modelo_web.py
uv run --locked python space/preparar_lite.py
uv run --locked python -m http.server 8000 --bind 127.0.0.1 --directory space/sitio
```

Abrimos [http://127.0.0.1:8000](http://127.0.0.1:8000). La preparación verifica mediante SHA-512 la distribución de Gradio Lite, aplica el parche de dependencias de arranque y construye `space/sitio/` en una carpeta temporal antes de sustituir el sitio. No ejecutar dos preparaciones simultáneamente y detener el servidor durante la reconstrucción. Si falta un recurso o se detecta un puntero Git LFS en lugar del ONNX, el proceso se interrumpe.

Para publicar la revisión hay que desplegar los recursos estáticos generados y conservar el README con la cabecera YAML del Space (`sdk: static`, `app_file: index.html`). No usar el README raíz como sustituto del [README del Space](space/README.md), ni omitir la licencia de Gradio Lite. La carpeta generada `space/sitio/` está excluida de Git. La publicación y las pruebas reales en navegador quedan pendientes.

[Exportar detector](exportar_modelo_web.py) · [Preparar página](space/preparar_lite.py) · [Entrada HTML](space/index.html) · [Gradio Lite](https://huggingface.co/blog/gradio-lite) · [CLIP web](https://huggingface.co/Xenova/clip-vit-base-patch32)

## Pruebas de formatos de imagen

La batería de [pruebas_formatos](pruebas_formatos/README.md) parte de una misma fotografía de humo y genera variantes JPEG, PNG, WebP, TIFF, GIF y otros formatos, con casos negativos deliberados. La lectura depende de los códecs de Pillow en cada entorno. La recompresión, la profundidad de bits y la conversión de color pueden cambiar los píxeles y la confianza de YOLO; una sola fotografía no basta para evaluar la robustez del detector a todos los formatos.

El tratamiento de imágenes corrige EXIF y usa el rango nominal conocido de las imágenes enteras de hasta 16 bits, en lugar de inferir la profundidad efectiva a partir del máximo observado. Las imágenes de coma flotante o profundidades no admitidas requieren conversión previa. Un TIFF con 12 bits efectivos almacenados en 16 puede necesitar `a_rgb(imagen, bits_efectivos=12)` si conocemos esa información; el selector de la demo no expone ese parámetro.

Podemos generar una batería ampliada (hasta 25 variantes) en una carpeta nueva y comprobarla sin cargar YOLO:

```console
uv run --locked python pruebas_formatos/generar.py space/ejemplos/ejemplo_2.jpg pruebas_formatos/fotos_ampliadas --ampliado
uv run --locked python pruebas_formatos/probar_local.py . pruebas_formatos/fotos_ampliadas .trabajo/resultados_formatos.csv --solo-formatos
```

Para incluir inferencia YOLO, con los pesos verificados y sin activar CLIP:

```console
uv run --locked python pruebas_formatos/probar_local.py . pruebas_formatos/fotos_ampliadas .trabajo/resultados_formatos_yolo.csv
```

AVIF, HEIF y JPEG 2000 pueden depender de códecs opcionales; el generador informa si no están disponibles (para HEIC utiliza opcionalmente `pillow-heif`). Los errores de lectura, conversión e inferencia se registran por separado. Los formatos rechazados intencionadamente no implican un fallo de la batería, que no sustituye una suite de aserciones. Los CSV de `pruebas_formatos/` corresponden al PR histórico, y las pruebas de navegador allí registradas miden principalmente lectura, no paridad completa de la inferencia. No sobrescribir esos CSV al comprobar la nueva versión.

## Consultar o repetir el entrenamiento

### Consultar sin entrenar

```console
uv run --locked jupyter lab Deteccion_fuego_y_humo.ipynb
```

El notebook conserva las salidas históricas y permite consultar la primera celda de lectura rápida de resultados sin dataset ni pesos. Las celdas nuevas sin salida necesitan ejecución y validación. Para probar una foto sin entrenar, utilizar la celda «Probamos otra fotografía sin repetir el entrenamiento» después de descargar y verificar los pesos de `space/`.

### Reevaluar la cascada de la entrega sin entrenar

En el anexo final «Reevaluar la cascada publicada sin volver a entrenar», activar `EVALUAR_DEMO_PUBLICADA = True` y ejecutar únicamente esa celda desde la raíz. Requiere los pesos reales, los JSON de la entrega, las dependencias de evaluación externa y acceso a Pyro-SDIS. Genera `.trabajo/eval-publicada-.../metricas_demo_publicada.csv`, avisos por foto y procedencia, sin modificar los archivos publicados. Es una evaluación retrospectiva local, no una prueba ciega ni una prueba de Gradio Lite.

### Repetir el experimento completo

Colocamos la colección original en `datasets/` junto al notebook o indicamos su ubicación mediante `FUEGO_DATOS`. Debe contener `data.yaml` y `train`, `valid`, `test`, con subdirectorios `images` y `labels`. Para reproducir las cifras históricas se necesita la colección local completa de la entrega; el subconjunto Roboflow por sí solo no es suficiente.

Una vez incorporadas las dependencias de entrenamiento pendientes, abrimos JupyterLab y ejecutamos desde la raíz. Se comprueba la huella de los pesos base oficiales, se auditan las anotaciones, se agrupan escenas y se construye una partición independiente. Se necesitan espacio en disco, tiempo de cómputo y conexión para descargar pesos y datos externos; es aconsejable disponer de GPU compatible para los entrenamientos.

Los parámetros `EJECUTAR_VARIANTES = False` y `EJECUTAR_FONDOS = False` mantienen desactivados los dos experimentos adicionales. `EVALUAR_DEMO_EXACTA = True` activa la comprobación local de la cascada durante la ejecución principal. La evaluación externa no es una prueba rápida.

Si queremos ejecutar el notebook completo por consola y guardar la salida sin sobrescribir el cuaderno entregado:

```console
uv run --locked python -m ipykernel install --sys-prefix --name fuego-humo --display-name "Fuego y humo (uv)"
uv run --locked python -m nbconvert --to notebook --execute --output Deteccion_fuego_y_humo_ejecucion --output-dir .trabajo --ExecutePreprocessor.kernel_name=fuego-humo --ExecutePreprocessor.timeout=-1 Deteccion_fuego_y_humo.ipynb
```

Cada ejecución crea `.trabajo/experimento-.../`, donde guarda el dataset preparado, checkpoints, registros, nuevos CSV en `resultados/` y los artefactos de un candidato en `space_candidata_.../`. Los resultados de la entrega y los archivos originales de `space/` no se sustituyen automáticamente. El script de exportación web sigue apuntando a `space/`; antes de publicar nuevos pesos hay que validar el candidato y preparar conjuntamente sus pesos, configuración, ejemplos, embeddings y verificador, regenerar el ONNX y comprobar la aplicación completa. Nunca mezclar pesos nuevos con un ONNX o verificador de una versión anterior.

El módulo `externo.py` utiliza cachés vinculadas a la procedencia de los datos y del modelo. Los manifiestos históricos sin metadatos no se reutilizan como si fueran válidos. Para activar además la exclusión por SHA-256 respecto a la colección original en el entrenamiento completo, pasar a `externo.construir()` la auditoría en memoria `revision[["ruta", "sha256"]]` en la sección 13; el CSV histórico de auditoría no incluye esa columna. La comparación de contenido exacto no sustituye una búsqueda de duplicados visuales.

[Preparación de datos](preparacion.py) · [Evaluación de cajas](evaluacion.py) · [Evaluación externa](externo.py)

## Límites y siguientes experimentos

- Evaluar YOLO11n a 640 y YOLO11s a 512 frente al modelo elegido en validación, especialmente sobre cajas de humo de menos del 1 % de la imagen. Se activa con `EJECUTAR_VARIANTES`; requiere pesos base YOLO11s y SHA-256 en `FUEGO_YOLO11S_PESOS` y `FUEGO_YOLO11S_SHA256`.
- Ampliar el rango de learning rate y el presupuesto de Optuna, sin utilizar test para elegir hiperparámetros.
- Probar negativos difíciles como fondos en una copia del dataset de entrenamiento. Se activa con `EJECUTAR_FONDOS` tras revisar manualmente la ausencia de fuego y humo y preparar el fichero de revisión exigido por el notebook. No introducir escenas de las particiones reservadas.
- Reevaluar el umbral efectivo de la cascada, el efecto del área de las cajas y la compatibilidad PyTorch/ONNX Q4. Registrar diferencias de puntuación y decisiones, así como tiempos y memoria reales.
- Confirmar la generalización en cámaras y episodios nuevos, con sensibilidad por incidente y falsas alarmas por hora. La inspección repetida del test histórico y de B impide tratarlos como nuevos conjuntos ciegos.

## Código y pesos del modelo

En [GitHub](https://github.com/Ancorpais/CV_ProyectoFinal) conservamos el código, el notebook, el bloqueo y las evidencias históricas. En el [Space de referencia](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal) se publicaron los [pesos PyTorch](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/modelo.pt) y [ONNX](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/modelo.onnx). Comprobar la huella registrada de los pesos antes de utilizarlos.

Para mantener la aplicación Python, `space/requirements-uv.txt` contiene las dependencias de inferencia exportadas del bloqueo. Si se modifican las dependencias, el mantenedor revisa el nuevo `uv.lock` y vuelve a exportar:

```console
uv lock
uv export --locked --no-default-groups --no-emit-project --no-hashes --no-annotate --output-file space/requirements-uv.txt
```

Este comando actualiza el archivo de inferencia Python; no sustituye el entorno de Gradio Lite ni instala en Pyodide las dependencias de entrenamiento.

## Datos y atribución

Partimos de *IA_entreno_fuegoHumo_YOLO.ipynb* y de la colección proporcionada para el proyecto. Incluye la exportación [fire v8](https://universe.roboflow.com/custom-thxhn/fire-wrpgm/dataset/8) de *custom* en Roboflow Universe, atribuida a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), y secuencias adicionales identificadas por cámara o vídeo. No atribuimos automáticamente esa licencia a toda la colección local. Para el conjunto externo utilizamos [Pyro-SDIS v2.0](https://huggingface.co/datasets/pyronear/pyro-sdis), publicado por Pyronear bajo Apache 2.0.

Los dos ejemplos pertenecen al test reconstruido, según `resultados/particiones.csv`: el de fuego procede de `test/images` de la colección original y el de humo de una secuencia SDIS 07 que figuraba en `train/images` antes de rehacer las particiones. La procedencia original no equivale a la partición final de entrenamiento. `space/config.json` conserva los identificadores y rutas de origen.

Utilizamos [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [Optuna](https://optuna.org/), [Gradio](https://huggingface.co/docs/hub/spaces-sdks-gradio), [CLIP](https://huggingface.co/openai/clip-vit-base-patch32), Florence-2 y Marian. Consultar las licencias y atribuciones de cada componente y dataset, incluida la [licencia de Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
