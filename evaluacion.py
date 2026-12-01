"""Medimos los aciertos, las falsas alarmas y las omisiones de cada imagen."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


CLASES = ("fuego", "humo")
COLORES = ("#b5481c", "#156c88")


def dibujar_referencia(eje, imagen, cajas):
    eje.imshow(imagen)
    ancho, alto = imagen.size
    for clase, x, y, w, h in cajas:
        izquierda, arriba = (x - w / 2) * ancho, (y - h / 2) * alto
        eje.add_patch(Rectangle((izquierda, arriba), w * ancho, h * alto, fill=False,
                                edgecolor=COLORES[clase], linewidth=2))
        eje.text(izquierda, arriba, CLASES[clase], va="top", color="white", fontsize=8,
                 bbox={"facecolor": COLORES[clase], "edgecolor": "none", "pad": 1.3})
    eje.set_axis_off()


def esquinas(cajas):
    return np.array([[x-w/2, y-h/2, x+w/2, y+h/2] for _, x, y, w, h in cajas]).reshape(-1, 4)


def solapamiento(caja, referencias):
    inicio = np.maximum(caja[:2], referencias[:, :2])
    fin = np.minimum(caja[2:], referencias[:, 2:])
    interseccion = np.prod(np.maximum(fin - inicio, 0), axis=1)
    area_referencia = np.prod(referencias[:, 2:] - referencias[:, :2], axis=1)
    area = np.prod(caja[2:] - caja[:2])
    return interseccion / np.maximum(area + area_referencia - interseccion, 1e-12)


def emparejar(cajas, predicciones, iou=0.50):
    originales = esquinas(cajas)
    clases = np.array([c[0] for c in cajas], dtype=int)
    libres = np.ones(len(cajas), dtype=bool)
    aciertos = []
    # Recorremos de mayor a menor confianza y usamos cada referencia como máximo una vez.
    for clase, confianza, *caja in sorted(predicciones, key=lambda p: -p[1]):
        candidatos = np.flatnonzero((clases == clase) & libres)
        acierto = False
        if len(candidatos):
            ious = solapamiento(np.array(caja), originales[candidatos])
            mejor = int(ious.argmax())
            if ious[mejor] >= iou:
                libres[candidatos[mejor]] = False
                acierto = True
        aciertos.append((int(clase), float(confianza), acierto, *caja))
    return aciertos


def inferir_particion(modelo, carpeta, tabla, lado, dispositivo):
    referencias = tabla.set_index("id").cajas.to_dict()
    predicciones = {}
    resultados = modelo.predict(source=str(carpeta), stream=True, batch=8, imgsz=lado, device=dispositivo,
                                conf=0.05, iou=0.70, rect=False, half=False, max_det=300, verbose=False)
    for resultado in resultados:
        clave = Path(resultado.path).stem
        cajas = resultado.boxes.cpu()
        filas = zip(cajas.cls.int().tolist(), cajas.conf.tolist(), *cajas.xyxyn.numpy().T)
        predicciones[clave] = emparejar(referencias[clave], filas)
    assert set(predicciones) == set(referencias)
    return predicciones


def contar(tabla, predicciones, umbral):
    filas = []
    for foto in tabla.itertuples():
        total = np.zeros(2, dtype=int)
        vp = np.zeros(2, dtype=int)
        for clase, confianza, acierto, *_ in predicciones[foto.id]:
            if confianza >= umbral:
                total[clase] += 1
                vp[clase] += int(acierto)
        for clase, anotadas in enumerate((foto.fuego, foto.humo)):
            filas.append((foto.id, foto.grupo, CLASES[clase], int(vp[clase]),
                          int(total[clase]-vp[clase]), int(anotadas-vp[clase])))
    return pd.DataFrame(filas, columns=["id", "grupo", "Clase", "VP", "FP", "FN"])


def puntuaciones(cuentas):
    resumen = cuentas.groupby("Clase")[["VP", "FP", "FN"]].sum()
    resumen.loc["total micro"] = resumen.sum()
    vp, fp, fn = (resumen[c] for c in ("VP", "FP", "FN"))
    resumen["Precisión"] = vp / (vp + fp).clip(lower=1)
    resumen["Sensibilidad"] = vp / (vp + fn).clip(lower=1)
    resumen["F1"] = 2*vp / (2*vp + fp + fn).clip(lower=1)
    resumen["F2"] = 5*vp / (5*vp + fp + 4*fn).clip(lower=1)
    return resumen


def ejemplos_comentados(tabla, cuentas, incluir_error=True):
    por_imagen = cuentas.groupby("id")[["VP", "FP", "FN"]].sum()
    seleccion = []
    usados = set()
    for clase in CLASES:
        candidatas = tabla[tabla[clase].gt(0)].copy()
        aciertos = cuentas.loc[cuentas.Clase.eq(clase) & cuentas.VP.gt(0), "id"]
        candidatas["acierto"] = candidatas.id.isin(aciertos)
        candidatas["origen"] = candidatas.ruta.str.startswith("test/")
        candidatas = candidatas[~candidatas.id.isin(usados)].sort_values(
            ["acierto", "origen", "id"], ascending=[False, False, True])
        if not candidatas.empty:
            fila = candidatas.iloc[0]
            frase = "Localizamos" if fila.acierto else "Buscamos"
            seleccion.append((f"{frase} {clase}", fila.id))
            usados.add(fila.id)
    if incluir_error:
        candidatas = por_imagen.loc[~por_imagen.index.isin(usados) & (por_imagen.FP + por_imagen.FN).gt(0)]
        if not candidatas.empty:
            seleccion.append(("Revisamos un error", candidatas.sort_index().index[0]))
    return seleccion
