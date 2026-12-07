"""Generamos la batería de pruebas de formato a partir de la foto de humo del ejemplo 2 del Space.

Cada archivo prueba un formato o una variante que puede llegar a la demo al subir una foto.
Uso: python pruebas_formatos/generar.py space/ejemplos/ejemplo_2.jpg pruebas_formatos/fotos [16x9]
Con el tercer argumento escribimos además miniaturas (la prueba en el navegador solo necesita decodificarlas).
"""
import io
import sys
from pathlib import Path

import numpy as np

from PIL import Image

try:  # HEIC necesita pillow-heif; si no está instalado, omitimos ese archivo
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC = True
except ImportError:
    HEIC = False

ORIGEN = Path(sys.argv[1])
SALIDA = Path(sys.argv[2])
MINI = tuple(int(v) for v in sys.argv[3].split("x")) if len(sys.argv) > 3 else None


def variantes(foto):
    gris = foto.convert("L")
    rgba = foto.convert("RGBA")
    rgba.putalpha(Image.linear_gradient("L").resize(foto.size))
    rotada = foto.transpose(Image.Transpose.ROTATE_90)  # la guardamos girada y marcamos EXIF orientación 6
    exif = Image.Exif()
    exif[0x0112] = 6
    marco2 = foto.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return [
        # (archivo, descripción, función que escribe los bytes)
        ("jpeg_base.jpg", "JPEG estándar", lambda b: foto.save(b, "JPEG", quality=95)),
        ("jpeg_progresivo.jpg", "JPEG progresivo", lambda b: foto.save(b, "JPEG", quality=95, progressive=True)),
        ("jpeg_cmyk.jpg", "JPEG en CMYK (imprenta)", lambda b: foto.convert("CMYK").save(b, "JPEG", quality=95)),
        ("jpeg_gris.jpg", "JPEG en escala de grises", lambda b: gris.save(b, "JPEG", quality=95)),
        ("jpeg_exif_girada.jpg", "JPEG con orientación EXIF (foto de móvil)", lambda b: rotada.save(b, "JPEG", quality=95, exif=exif)),
        ("png_rgb.png", "PNG", lambda b: foto.save(b, "PNG")),
        ("png_transparencia.png", "PNG con transparencia", lambda b: rgba.save(b, "PNG")),
        ("png_16bits.png", "PNG de 16 bits en gris", lambda b: Image.fromarray(np.asarray(gris).astype(np.uint16) * 257).save(b, "PNG")),
        ("png_paleta.png", "PNG con paleta de 256 colores", lambda b: foto.quantize(256).save(b, "PNG")),
        ("webp_perdida.webp", "WebP con pérdida", lambda b: foto.save(b, "WEBP", quality=90)),
        ("webp_sin_perdida.webp", "WebP sin pérdida", lambda b: foto.save(b, "WEBP", lossless=True)),
        ("avif.avif", "AVIF", lambda b: foto.save(b, "AVIF", quality=80)),
        ("heic.heic", "HEIC (iPhone)", lambda b: foto.save(b, "HEIF", quality=90)),
        ("gif_animado.gif", "GIF animado (2 fotogramas)", lambda b: foto.save(b, "GIF", save_all=True, append_images=[marco2], duration=500, loop=0)),
        ("bmp.bmp", "BMP", lambda b: foto.save(b, "BMP")),
        ("tiff.tiff", "TIFF", lambda b: foto.save(b, "TIFF", compression="tiff_lzw")),
        ("jpeg2000.jp2", "JPEG 2000", lambda b: foto.save(b, "JPEG2000")),
        ("webp_con_extension_jpg.jpg", "WebP con extensión .jpg", lambda b: foto.save(b, "WEBP", quality=90)),
        ("jpeg_truncado.jpg", "JPEG dañado (cortado a la mitad)", None),
        ("svg_vectorial.svg", "SVG (dibujo vectorial)", None),
    ]


def escribir(foto, carpeta):
    carpeta.mkdir(parents=True, exist_ok=True)
    filas = []
    for nombre, descripcion, guardar in variantes(foto):
        if nombre.endswith(".heic") and not HEIC:
            continue
        if nombre == "jpeg_truncado.jpg":
            datos = io.BytesIO()
            foto.save(datos, "JPEG", quality=95)
            contenido = datos.getvalue()[: len(datos.getvalue()) // 2]
        elif nombre == "svg_vectorial.svg":
            contenido = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{foto.width}" height="{foto.height}">'
                         '<rect width="100%" height="100%" fill="#87a9c9"/>'
                         '<circle cx="50%" cy="60%" r="20%" fill="#9aa3a8"/></svg>').encode()
        else:
            datos = io.BytesIO()
            guardar(datos)
            contenido = datos.getvalue()
        (carpeta / nombre).write_bytes(contenido)
        filas.append((nombre, descripcion, len(contenido)))
    return filas


with Image.open(ORIGEN) as original:
    foto = original.convert("RGB")
completas = escribir(foto, SALIDA)
if MINI:
    escribir(foto.resize(MINI, Image.Resampling.LANCZOS), SALIDA.parent / (SALIDA.name + "_mini"))
for nombre, descripcion, tamano in completas:
    print(f"{nombre:28s} {tamano/1024:8.1f} KB  {descripcion}")
