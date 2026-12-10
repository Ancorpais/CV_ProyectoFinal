# ¿Qué ganamos con los cambios del detector?

El 10 de diciembre de 2026 volvimos a entrenar YOLO con los cambios de `main` (`5007f24`). Elegimos **YOLO11s a 512 píxeles** por su mAP50–95 en validación. En las mismas 413 fotos de prueba localizamos **24 objetos más** que con el YOLO11n de la entrega y dibujamos cinco cajas falsas menos. [Notebook ejecutado](../../Deteccion_fuego_y_humo_ejecucion.ipynb)

## Qué medimos en las fotos del proyecto

Comprobamos por huella SHA-256 que repetíamos el reparto de la entrega. Entrenamos con 2.051 fotos, elegimos la configuración con 388 y evaluamos en 413 fotos de 138 grupos. En estas últimas contamos 261 objetos de fuego y 305 de humo. Para los aciertos y el F1 exigimos la clase correcta, confianza de 0,10 y un solapamiento de al menos 0,50. Con la mAP50–95 medimos también cuánto se ajustan las cajas al objeto al exigir solapamientos cada vez mayores.

| Detector | mAP50 | mAP50–95 | F1 global | Fuegos localizados | Humos localizados | Cajas falsas |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n de la entrega | 0,2245 | 0,0872 | 0,3035 | 121/261 | 86/305 | 591 |
| YOLO11n reentrenado | 0,2501 | 0,0974 | 0,2997 | 119/261 | 89/305 | 614 |
| **YOLO11s a 512** | **0,2796** | **0,1130** | **0,3341** | **130/261** | **101/305** | **586** |

Con YOLO11s recuperamos 15 humos más y seguimos omitiendo 204. Las cajas falsas de fuego bajaron de 320 a 298 y las de humo subieron de 271 a 288. Medimos una ganancia de 3,05 puntos en el F1 global. Al remuestrear los 138 grupos 5.000 veces obtuvimos un intervalo del 95 % de −0,41 a +6,43 puntos. Como reutilizamos el test histórico y una sola semilla, la magnitud de la mejora en escenas nuevas sigue abierta. [Detalle por clase](comparacion_detectores.csv) · [Intervalos por grupo](comparacion_pareada_intervalos.csv)

![Comparamos la localización de objetos en el test y los avisos por foto en cámaras externas](comparacion.png)

## Qué aprendimos al cambiar el entrenamiento

- **Modelo y resolución.** Mantuvimos el lote en 32. En validación obtuvimos una mAP50–95 de 0,1263 con YOLO11n a 512, de 0,1297 con YOLO11n a 640 y de 0,1471 con YOLO11s a 512. De los 148 humos que ocupaban menos del 1 % de la foto localizamos 28, 44 y 50, respectivamente. [Variantes en validación](variantes_resolucion.csv)
- **Optuna y parada temprana.** En cuatro ensayos de seis épocas elegimos una tasa inicial de 0,000254 y `mosaic=0,35`. Con YOLO11n y paciencia de 10, al permitir 100 épocas paramos en la 42. Al reevaluar los mejores pesos obtuvimos 0,1199 de mAP50–95 en validación, frente a 0,1266 con el límite de 36 épocas. [Ensayos](optuna.csv) · [Comparación de paradas](comparacion_parada.csv)
- **Fotos de fondo.** Revisamos visualmente 43 candidatas de la partición externa A e incorporamos 26 al entrenamiento de YOLO11n. En validación recuperamos 80 de 356 humos, frente a 70 en el control. En la partición externa B también subieron los avisos correctos, de 210 a 218, pero las falsas alarmas pasaron de 275 a 282 y el AUC bajó de 0,593 a 0,588. [Validación](fondos_validacion.csv) · [Prueba externa](fondos_externa_B.csv) · [Fondos incorporados](fondos_revisados.csv)

## Qué ocurre en otras cámaras

Aplicamos el umbral de la demo a las mismas 1.154 fotos de 104 cámaras del conjunto B de Pyro-SDIS. Contamos un aviso cuando el detector señala humo al menos una vez en la foto. En las 415 fotos con humo, YOLO11s avisó en **297 (71,6 %)** frente a **269 (64,8 %)** con el detector original. En las 739 fotos sin humo, bajamos de **329 (44,5 %)** a **303 (41,0 %)** falsas alarmas. Al remuestrear cámaras, la ganancia en avisos correctos quedó entre +0,5 y +13,1 puntos. Para las falsas alarmas, el intervalo fue de −8,5 a +1,8 puntos. [Resultados por detector](comparacion_externa.csv) · [Avisos por foto](avisos_por_foto_B.csv) · [Intervalos por cámara](intervalos_externos.csv)

Al activar el filtro de visión clásica y CLIP del YOLO11n reentrenado, pasamos de 275 a 107 falsas alarmas y de 210 a 163 avisos correctos. Reducimos el trabajo de revisión a costa de perder 47 fotos con humo. Evaluamos YOLO11s sin filtro. Para utilizar un filtro con esos pesos tendríamos que volver a ajustarlo con las propuestas de YOLO11s. [Comparación externa](comparacion_externa.csv)

## Cómo comprobar los resultados

- En las dos fotos de la demo podemos comparar las cajas de la entrega y las del nuevo detector sobre la misma imagen. Conservamos ambos pesos para reproducir los ejemplos con `uv run --locked python resultados/reevaluacion_2026-12-10/comparar_ejemplos.py`. [Ejemplos anotados](ejemplos.png) · [Código de la comparación](comparar_ejemplos.py)
- En el navegador probamos los dos ejemplos de la entrega con y sin filtro. En las cuatro consultas obtuvimos los mismos recuentos por clase que en Python. También probamos 25 archivos con distintos formatos y documentamos las diferencias. [Prueba de Gradio Lite](paridad_navegador.csv) · [Resultados por formato](formatos_25_yolo.csv)
- Para reproducir la ejecución utilizamos el entorno bloqueado con `uv`, la semilla 42 y una RTX 5070 Ti. Leímos las imágenes desde disco, activamos los dos entrenamientos opcionales y verificamos los pesos iniciales de YOLO11s. Indicamos su ruta en `FUEGO_YOLO11S_PESOS`, su huella `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` en `FUEGO_YOLO11S_SHA256` y la ruta de `fondos_revisados.csv` en `FUEGO_FONDOS_REVISADOS`. Usamos la revisión `49a954494814a7a0c48d46831fb106123ee520dd` de Pyro-SDIS. Apartamos tres fotos con cajas fuera de imagen y dos pares de copias con anotaciones incompatibles. [Registro de exclusiones](exclusiones_anotaciones.csv)
- Guardamos los pesos entrenados de YOLO11s en esta carpeta local como `yolo11s_512.pt`, con SHA-256 `d4083bea9fc46f89314c13993842c739b7cb7758cfe3b6a979a82126ee6a5f6a`. Publicamos este detector como opción principal. [Pesos de YOLO11s](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal/blob/main/yolo11s_512.pt) · [Demo](https://huggingface.co/spaces/Ancorpais/CV_ProyectoFinal)
