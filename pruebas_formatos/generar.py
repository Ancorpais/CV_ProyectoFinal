"""Genera las imagenes de prueba de formato de la demo de fuego y humo.

Uso:
    python pruebas_formatos/generar.py space/ejemplos/ejemplo_2.jpg pruebas_formatos/fotos
    python pruebas_formatos/generar.py space/ejemplos/ejemplo_2.jpg pruebas_formatos/fotos 16x9

Con --ampliado se incluyen cinco casos radiometricos adicionales. Para mantener
los CSV originales comparables, usar una carpeta diferente para esos casos.
Las miniaturas sirven para comprobar decodificacion, no precision de YOLO.
"""

import argparse
import io
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, features, __version__ as version_pillow


# Los formatos opcionales dependen de los codecs de la instalacion local.
OPCIONALES = {
    "avif.avif": "AVIF",
    "heic.heic": "HEIF",
    "jpeg2000.jp2": "JPEG2000",
}
CASOS_AMPLIADOS = {
    "png_16bits_rango_bajo.png",
    "tiff_16bits.tiff",
    "tiff_16bits_12efectivos.tiff",
    "tiff_32bits_entero.tiff",
    "tiff_float32.tiff",
}


def dimensiones_mini(texto):
    """Interpreta ANCHOxALTO y rechaza dimensiones no positivas."""
    if not re.fullmatch(r"[0-9]+[xX][0-9]+", texto):
        raise argparse.ArgumentTypeError("Usa el formato ANCHOxALTO, por ejemplo 16x9.")
    ancho, alto = map(int, texto.lower().split("x"))
    if ancho <= 0 or alto <= 0:
        raise argparse.ArgumentTypeError("Las dimensiones deben ser positivas.")
    return ancho, alto


def registrar_codecs():
    """Registra el codificador HEIF opcional y comprueba los otros codecs."""
    try:
        import pillow_heif
    except ImportError:
        pass
    else:
        pillow_heif.register_heif_opener()

    Image.init()
    disponibles = set(features.get_supported())
    return {
        "AVIF": "avif" in disponibles and "AVIF" in Image.SAVE,
        "HEIF": "HEIF" in Image.SAVE,
        "JPEG2000": "jpg_2000" in disponibles and "JPEG2000" in Image.SAVE,
    }


def cargar_foto(ruta):
    """Establece una referencia RGB de 8 bits con orientacion normalizada."""
    with Image.open(ruta) as original:
        original.load()
        if original.mode.startswith("I") or original.mode == "F":
            raise ValueError("La foto de referencia debe ser de 8 bits; convierte antes las imagenes de alta profundidad.")
        foto = ImageOps.exif_transpose(original).convert("RGB")
    # Evitamos que EXIF, ICC u otros metadatos de origen se propaguen a las
    # variantes. No hacemos gestion del color ICC: la referencia es el RGB
    # decodificado por Pillow (la foto del ejemplo no contiene perfil ICC).
    foto.info.clear()
    return foto


def jpeg_truncado(foto, destino):
    datos = io.BytesIO()
    foto.save(datos, "JPEG", quality=95)
    contenido = datos.getvalue()
    destino.write(contenido[:len(contenido) // 2])


def svg_vectorial(foto, destino):
    # Es un caso negativo de decodificacion; no representa la misma escena.
    destino.write((
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{foto.width}" height="{foto.height}">'
        '<rect width="100%" height="100%" fill="#87a9c9"/>'
        '<circle cx="50%" cy="60%" r="20%" fill="#9aa3a8"/></svg>'
    ).encode("utf-8"))


def variantes(foto, ampliado=False):
    """Conserva los 20 nombres y parametros de la bateria original."""
    gris = foto.convert("L")
    gris8 = np.asarray(gris, dtype=np.uint8)
    gris16 = Image.fromarray(gris8.astype(np.uint16) * 257)
    rgba = foto.convert("RGBA")
    rgba.putalpha(Image.linear_gradient("L").resize(foto.size))

    # ROTATE_90 gira en sentido antihorario; la orientacion EXIF 6 aplica
    # la transformacion inversa (90 grados horarios) al leer la imagen.
    rotada = foto.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6
    marco2 = foto.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    casos = [
        ("jpeg_base.jpg", "JPEG estandar", lambda b: foto.save(b, "JPEG", quality=95)),
        ("jpeg_progresivo.jpg", "JPEG progresivo", lambda b: foto.save(b, "JPEG", quality=95, progressive=True)),
        ("jpeg_cmyk.jpg", "JPEG en CMYK (imprenta)", lambda b: foto.convert("CMYK").save(b, "JPEG", quality=95)),
        ("jpeg_gris.jpg", "JPEG en escala de grises", lambda b: gris.save(b, "JPEG", quality=95)),
        ("jpeg_exif_girada.jpg", "JPEG con orientacion EXIF", lambda b: rotada.save(b, "JPEG", quality=95, exif=exif)),
        ("png_rgb.png", "PNG RGB", lambda b: foto.save(b, "PNG")),
        ("png_transparencia.png", "PNG con transparencia", lambda b: rgba.save(b, "PNG")),
        ("png_16bits.png", "PNG de 16 bits en gris", lambda b: gris16.save(b, "PNG")),
        ("png_paleta.png", "PNG con paleta de 256 colores", lambda b: foto.quantize(256).save(b, "PNG")),
        ("webp_perdida.webp", "WebP con perdida", lambda b: foto.save(b, "WEBP", quality=90)),
        ("webp_sin_perdida.webp", "WebP sin perdida", lambda b: foto.save(b, "WEBP", lossless=True)),
        ("avif.avif", "AVIF", lambda b: foto.save(b, "AVIF", quality=80)),
        ("heic.heic", "HEIC (iPhone)", lambda b: foto.save(b, "HEIF", quality=90)),
        ("gif_animado.gif", "GIF animado (primer fotograma)", lambda b: foto.save(b, "GIF", save_all=True, append_images=[marco2], duration=500, loop=0)),
        ("bmp.bmp", "BMP", lambda b: foto.save(b, "BMP")),
        ("tiff.tiff", "TIFF", lambda b: foto.save(b, "TIFF", compression="tiff_lzw")),
        ("jpeg2000.jp2", "JPEG 2000", lambda b: foto.save(b, "JPEG2000")),
        ("webp_con_extension_jpg.jpg", "WebP con extension .jpg", lambda b: foto.save(b, "WEBP", quality=90)),
        ("jpeg_truncado.jpg", "JPEG danado (cortado a la mitad)", lambda b: jpeg_truncado(foto, b)),
        ("svg_vectorial.svg", "SVG (dibujo vectorial)", lambda b: svg_vectorial(foto, b)),
    ]

    if ampliado:
        # Casos de regresion para a_rgb(): profundidades y rangos nominales.
        rango_bajo = Image.fromarray(gris8.astype(np.uint16))
        gris12 = Image.fromarray(((gris8.astype(np.uint32) * 4095 + 127) // 255).astype(np.uint16))
        entero32 = Image.fromarray(gris8.astype(np.int32) - 128)
        flotante32 = Image.fromarray(gris8.astype(np.float32) / np.float32(255))
        casos.extend([
            ("png_16bits_rango_bajo.png", "PNG 16 bits con valores <= 255", lambda b: rango_bajo.save(b, "PNG")),
            ("tiff_16bits.tiff", "TIFF 16 bits sin signo", lambda b: gris16.save(b, "TIFF")),
            ("tiff_16bits_12efectivos.tiff", "TIFF 16 bits con 12 efectivos no declarados", lambda b: gris12.save(b, "TIFF")),
            ("tiff_32bits_entero.tiff", "TIFF entero 32 bits (rechazo esperado)", lambda b: entero32.save(b, "TIFF")),
            ("tiff_float32.tiff", "TIFF float32 (rechazo esperado)", lambda b: flotante32.save(b, "TIFF")),
        ])

    return casos


def preparar_destino(carpeta, casos, codecs, origen=None):
    """Evita sobrescribir el origen o mezclar fixtures antiguas y nuevas."""
    nombres = {nombre for nombre, _, _ in casos}
    omitidos = {
        nombre for nombre in nombres
        if nombre in OPCIONALES and not codecs[OPCIONALES[nombre]]
    }
    no_generados = omitidos | (CASOS_AMPLIADOS - nombres)

    if carpeta.exists() and not carpeta.is_dir():
        raise ValueError(f"El destino no es una carpeta: {carpeta}")
    if origen is not None and any(
        (carpeta / nombre).resolve() == origen.resolve()
        for nombre in nombres - omitidos
    ):
        raise ValueError("La generacion sobrescribiria la fotografia original.")

    antiguos = sorted(nombre for nombre in no_generados if (carpeta / nombre).exists())
    if antiguos:
        raise ValueError(
            f"En {carpeta} hay casos que no se regenerarian: {', '.join(antiguos)}. "
            "Usa otra carpeta vacia o habilita los codecs/casos correspondientes. "
            "No se ha eliminado ningun archivo."
        )

    if carpeta.is_dir():
        ajenos = sorted(p.name for p in carpeta.iterdir() if p.name not in nombres)
        if ajenos:
            print(f"AVISO: archivos ajenos conservados en {carpeta}: {', '.join(ajenos)}. "
                  "probar_local.py recorre toda la carpeta.", file=sys.stderr)
    return omitidos


def escribir(carpeta, casos, omitidos):
    """Escribe un conjunto ya comprobado y devuelve nombre, descripcion y tamano."""
    carpeta.mkdir(parents=True, exist_ok=True)
    filas = []
    for nombre, descripcion, guardar in casos:
        if nombre in omitidos:
            print(f"OMITIDO {nombre}: codificador {OPCIONALES[nombre]} no disponible", file=sys.stderr)
            continue
        # Codificar antes de escribir evita reemplazar un archivo existente
        # por bytes incompletos si falla el codificador.
        try:
            with io.BytesIO() as datos:
                guardar(datos)
                contenido = datos.getvalue()
        except (OSError, ValueError, KeyError) as error:
            raise RuntimeError(f"No se pudo codificar {nombre}: {error}") from error
        (carpeta / nombre).write_bytes(contenido)
        filas.append((nombre, descripcion, len(contenido)))
    return filas


def mostrar_resultados(carpeta, filas):
    print(f"\n{carpeta} ({len(filas)} archivos generados)")
    for nombre, descripcion, tamano in filas:
        print(f"{nombre:32s} {tamano / 1024:8.1f} KiB  {descripcion}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origen", type=Path, help="Fotografia de referencia")
    parser.add_argument("salida", type=Path, help="Carpeta de imagenes generadas")
    parser.add_argument("mini", nargs="?", type=dimensiones_mini, help="Miniaturas, por ejemplo 16x9")
    parser.add_argument("--ampliado", action="store_true", help="Incluye cinco casos radiometricos adicionales")
    args = parser.parse_args(argv)

    try:
        codecs = registrar_codecs()
        foto = cargar_foto(args.origen)
        # Comprueba ambos destinos antes de modificar archivos.
        casos = variantes(foto, args.ampliado)
        planes = [(args.salida, casos, preparar_destino(args.salida, casos, codecs, args.origen))]
        if args.mini:
            carpeta_mini = args.salida.with_name(args.salida.name + "_mini")
            miniatura = foto.resize(args.mini, Image.Resampling.LANCZOS)
            casos_mini = variantes(miniatura, args.ampliado)
            planes.append((carpeta_mini, casos_mini,
                           preparar_destino(carpeta_mini, casos_mini, codecs, args.origen)))

        print(f"Pillow {version_pillow} | NumPy {np.__version__}")
        print(f"Origen: {args.origen} ({foto.width}x{foto.height}, RGB)")
        for carpeta, casos, omitidos in planes:
            filas = escribir(carpeta, casos, omitidos)
            mostrar_resultados(carpeta, filas)
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
