# Pruebas de formato de imagen

Comprobamos qué fotografías puede analizar la demo según su formato. Partimos de la foto de humo del ejemplo 2 (`space/ejemplos/ejemplo_2.jpg`) y la guardamos en 20 formatos y variantes con [generar.py](generar.py). Así, si un formato cambia el resultado, se debe al formato y no a la escena.

Probamos dos entornos:

- **Space público (navegador).** Gradio Lite 5.45 ejecuta Python con Pyodide 0.27.3, que trae **Pillow 10.2.0** con JPEG, PNG, WebP, TIFF, BMP y GIF, pero **sin AVIF, HEIF ni JPEG 2000**. Cargamos ese mismo Pyodide en la página del Space y abrimos cada archivo con el código de la app. [Resultados](resultados_navegador.csv)
- **Demo local (`space/app.py`).** Pillow 12.2.0, la versión de `uv.lock`, con el modelo de `space/modelo.pt` y el umbral 0,10. [Resultados](resultados_local.csv) · [Script](probar_local.py)

## Resultado

| Archivo | Space (navegador) | Local | Confianza del humo (local) |
| --- | --- | --- | ---: |
| JPEG estándar, progresivo, en gris o CMYK | Sí | Sí | 0,132–0,147 |
| JPEG con orientación EXIF (foto de móvil) | Sí, se endereza | Sí, se endereza | 0,169 |
| PNG RGB, con transparencia o con paleta | Sí | Sí | 0,142–0,150 |
| PNG de 16 bits | Sí, **tras la corrección** | Sí, **tras la corrección** | 0,128 |
| WebP con y sin pérdida | Sí | Sí | 0,134–0,150 |
| WebP con extensión `.jpg` | Sí | Sí | 0,134 |
| BMP, TIFF, GIF animado | Sí | Sí | 0,142–0,150 |
| AVIF | **No**: aviso | Sí | 0,346 |
| HEIC (iPhone) | **No**: aviso | Sí, gracias a `pi-heif`, que Ultralytics instala por su cuenta | 0,147 |
| JPEG 2000 | **No**: aviso | Sí | 0,150 |
| JPEG dañado | No: aviso | No: error | — |
| SVG | No: aviso | No: error | — |

La foto original da una confianza de 0,150. Los formatos sin pérdida la reproducen; los que comprimen cambian algo los píxeles del penacho, que solo mide 11 × 12 píxeles, y la confianza se mueve entre 0,128 y 0,346. Con un objeto tan pequeño, la compresión de la foto basta para mover la puntuación alrededor del umbral.

## Qué hemos corregido

1. **PNG de 16 bits.** Pillow recorta a 255 los valores de 16 bits al pasar a RGB, así que la foto llegaba blanca al detector y no salía ninguna caja (brillo medio 255 frente a 111). Añadimos `a_rgb()` en `space/app.py`, que reescala esas imágenes, y la usamos en la demo local, en la del navegador y en Florence. En la demo local pedimos además la imagen sin convertir (`image_mode=None`), porque Gradio la pasaba a RGB antes de llegar a nuestro código.
2. **Formatos que el navegador no lee.** En vez del error de Python mostramos un aviso con los formatos que sí funcionan y conservamos la foto anterior.

## Pendiente de decidir

El navegador del visitante sí sabe abrir AVIF (Chrome, Edge, Firefox y Safari) y HEIC (Safari). Si queremos aceptarlos en el Space, la app puede pedir al navegador que convierta la foto a PNG cuando Pillow no la reconozca.
