"""Probamos cada archivo con el mismo flujo que la demo de Python: abrir, pasar a RGB y detectar.

Uso: python pruebas_formatos/probar_local.py . pruebas_formatos/fotos pruebas_formatos/resultados_local.csv
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError, __version__ as version_pil

sys.path.insert(0, sys.argv[1])  # raíz del repositorio
from space.app import a_rgb, configuracion, detectar  # noqa: E402

carpeta = Path(sys.argv[2])
umbral = configuracion()["confianza"]
filas = []
for ruta in sorted(carpeta.iterdir()):
    fila = {"Archivo": ruta.name}
    try:
        with Image.open(ruta) as imagen:
            fila["Formato detectado"] = imagen.format
            fila["Modo"] = imagen.mode
            antes = ImageOps.exif_transpose(imagen).convert("RGB")  # conversión de la versión publicada
            foto = a_rgb(imagen)
        fila["Tamaño tras EXIF"] = f"{foto.width}×{foto.height}"
        fila["Brillo medio antes"] = round(ImageStat.Stat(antes.convert("L")).mean[0])
        fila["Brillo medio ahora"] = round(ImageStat.Stat(foto.convert("L")).mean[0])
        _, _, cajas = detectar(foto, umbral)
        humo = [c for c in cajas if c[0] == "humo"]
        fila["Cajas"] = len(cajas)
        fila["Confianza humo"] = max((c[1] for c in humo), default=None)
    except (UnidentifiedImageError, OSError) as error:
        fila["Error"] = f"{type(error).__name__}: {str(error)[:60]}"
    filas.append(fila)
tabla = pd.DataFrame(filas).set_index("Archivo")
print(f"Pillow {version_pil}")
print(tabla.to_string())
tabla.to_csv(sys.argv[3])
