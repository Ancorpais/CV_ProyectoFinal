"""Comprueba los formatos de imagen con la demo local de fuego y humo.

Uso:
    python pruebas_formatos/probar_local.py . pruebas_formatos/fotos pruebas_formatos/resultados_local.csv

Con --solo-formatos se comprueban la lectura y a_rgb() sin cargar YOLO.
No se evalua CLIP ni Florence-2. Las miniaturas sirven para probar lectura,
no para comparar las detecciones con las fotografias a resolucion original.
"""

import argparse
import importlib
import logging
import math
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps, ImageStat, __version__ as version_pil


# Conservamos los nombres y el orden de las columnas del CSV original.
COLUMNAS = [
    "Archivo", "Formato detectado", "Modo", "Tamaño tras EXIF",
    "Brillo medio antes", "Brillo medio ahora", "Cajas", "Confianza humo",
    "Error", "Resultado", "Etapa error", "Error conversión anterior",
    "Cajas fuego", "Cajas humo", "Umbral YOLO",
]

ERRORES_IMAGEN = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


def mensaje_error(error):
    return f"{type(error).__name__}: {error}"


def brillo_medio(foto):
    # Misma medida que el CSV original: media en escala de grises, redondeada.
    return round(ImageStat.Stat(foto.convert("L")).mean[0])


def importar_app(raiz):
    """Importa la aplicacion del repositorio indicado, no una copia del script."""
    esperado = (raiz / "space" / "app.py").resolve()
    if not esperado.is_file():
        raise FileNotFoundError(f"No se encuentra {esperado}")
    sys.path.insert(0, str(raiz))
    app = importlib.import_module("space.app")
    if Path(app.__file__).resolve() != esperado:
        raise RuntimeError(f"Se ha importado otro modulo: {app.__file__}")
    return app


def probar_archivo(ruta, app, umbral, solo_formatos=False):
    """Registra el resultado de cada etapa, aunque una imagen falle."""
    fila = {"Archivo": ruta.name, "Umbral YOLO": None if solo_formatos else umbral}
    etapa = "lectura"

    try:
        with Image.open(ruta) as imagen:
            fila["Formato detectado"] = imagen.format
            fila["Modo"] = imagen.mode
            # Image.open es perezoso: load detecta archivos truncados antes
            # de atribuir el fallo a la conversion o al detector.
            imagen.load()

            etapa = "conversion"
            # La conversion anterior es una referencia diagnostica. Si falla,
            # la nueva conversion debe poder probarse de forma independiente.
            try:
                antes = ImageOps.exif_transpose(imagen).convert("RGB")
                fila["Brillo medio antes"] = brillo_medio(antes)
            except ERRORES_IMAGEN as error:
                fila["Error conversión anterior"] = mensaje_error(error)

            foto = app.a_rgb(imagen)
            fila["Tamaño tras EXIF"] = f"{foto.width}×{foto.height}"
            fila["Brillo medio ahora"] = brillo_medio(foto)

            if solo_formatos:
                fila["Resultado"] = "FORMATO_OK"
                return fila

            etapa = "inferencia"
            # Entregamos la imagen original, no la imagen ya convertida.
            # detectar() aplica a_rgb() y el preprocesamiento de la demo.
            # El calculo previo del brillo es solo una comprobacion separada.
            _, _, cajas = app.detectar(imagen, umbral, verificar=False)
            fuego = [caja for caja in cajas if caja[0] == "fuego"]
            humo = [caja for caja in cajas if caja[0] == "humo"]
            fila["Cajas"] = len(cajas)
            fila["Cajas fuego"] = len(fuego)
            fila["Cajas humo"] = len(humo)
            # detectar devuelve las confianzas de la tabla (3 decimales).
            fila["Confianza humo"] = max((caja[1] for caja in humo), default=None)
            fila["Resultado"] = "OK"

    except Exception as error:
        fila["Etapa error"] = etapa
        fila["Error"] = mensaje_error(error)
        if etapa == "inferencia":
            # Incluye fallos del modelo y de la presentacion de detecciones.
            fila["Resultado"] = "ERROR_INFERENCIA"
            logging.exception("Error de deteccion en %s", ruta)
        elif isinstance(error, ERRORES_IMAGEN):
            fila["Resultado"] = "ERROR_LECTURA" if etapa == "lectura" else "ERROR_CONVERSION"
        else:
            fila["Resultado"] = "ERROR_INTERNO"
            logging.exception("Error inesperado en %s (%s)", ruta, etapa)

    return fila


def validar_rutas(raiz, carpeta, salida):
    if not raiz.is_dir() or not (raiz / "space" / "app.py").is_file():
        raise ValueError(f"Raiz del repositorio no valida: {raiz}")
    if not carpeta.is_dir():
        raise ValueError(f"Carpeta de imagenes no valida: {carpeta}")
    if salida.suffix.lower() != ".csv":
        raise ValueError("El archivo de salida debe tener extension .csv.")
    if salida.is_relative_to(carpeta):
        raise ValueError("El CSV debe estar fuera de la carpeta de imagenes de prueba.")
    if salida.exists() and not salida.is_file():
        raise ValueError(f"La salida no es un archivo: {salida}")

    # No filtramos por extension: hay casos deliberadamente mal nombrados
    # o invalidos. Omitimos solo directorios y archivos ocultos.
    archivos = sorted(
        ruta for ruta in carpeta.iterdir()
        if ruta.is_file() and not ruta.name.startswith(".")
    )
    if not archivos:
        raise ValueError(f"No hay archivos de prueba en {carpeta}")
    return archivos


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raiz", type=Path, help="Raiz del repositorio")
    parser.add_argument("carpeta", type=Path, help="Carpeta de imagenes de prueba")
    parser.add_argument("salida", type=Path, help="CSV de resultados")
    parser.add_argument("--solo-formatos", action="store_true", help="No carga YOLO ni ejecuta inferencia")
    args = parser.parse_args(argv)

    try:
        raiz = args.raiz.resolve()
        carpeta = args.carpeta.resolve()
        salida = args.salida.resolve()
        archivos = validar_rutas(raiz, carpeta, salida)
        app = importar_app(raiz)
        umbral = float(app.configuracion()["confianza"])
        if not math.isfinite(umbral) or not 0 <= umbral <= 1:
            raise ValueError("La confianza de YOLO en config.json no es valida.")

        if not args.solo_formatos:
            # La demo local carga YOLO al preparar su primer ejemplo.
            # Hacerlo aqui evita que la disponibilidad de codecs dependa
            # del orden de archivos y detecta fallos globales antes del CSV.
            pesos = raiz / "space" / "modelo.pt"
            if not pesos.is_file():
                raise FileNotFoundError(f"No se encuentran los pesos: {pesos}. Usa --solo-formatos para probar solo la lectura y conversion.")
            app.cargar_modelo()

        print(f"Python {sys.version.split()[0]} | Pillow {version_pil} | pandas {pd.__version__}")
        print(f"Aplicacion: {app.__file__}")
        if args.solo_formatos:
            print("Modo: solo formatos (sin YOLO; los codecs pueden diferir de la demo inicializada)")
        else:
            print(f"Modo: YOLO sin verificador | Confianza minima: {umbral:.4f}")

        filas = [probar_archivo(ruta, app, umbral, args.solo_formatos) for ruta in archivos]
        tabla = pd.DataFrame(filas, columns=COLUMNAS).set_index("Archivo")
        salida.parent.mkdir(parents=True, exist_ok=True)
        tabla.to_csv(salida, encoding="utf-8")
        print(tabla.to_string(na_rep=""))
        print("\nResumen:")
        print(tabla["Resultado"].value_counts().to_string())
        print(f"\nCSV: {salida}")

        # Los formatos rechazados se documentan: la bateria incluye casos
        # negativos deliberados. Un fallo de inferencia o de codigo si
        # provoca un codigo de salida no nulo, sin perder el informe.
        return int(tabla["Resultado"].isin(["ERROR_INFERENCIA", "ERROR_INTERNO"]).any())

    except Exception as error:
        logging.exception("No se pudo completar la bateria de pruebas")
        print(f"ERROR: {mensaje_error(error)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
