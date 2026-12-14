"""Revisamos las propuestas de fuego y humo de YOLO11s con CLIP congelado."""

import numpy as np
import torch
from torch.nn.functional import normalize

if __package__:
    from .verificacion import FRASES, REV_CLIP, cargar_clip, fusionar_clip_yolo11s, ventana_recorte
else:
    from verificacion import FRASES, REV_CLIP, cargar_clip, fusionar_clip_yolo11s, ventana_recorte


TEXTOS = {
    "fuego": ["a photo of bright orange flames burning", "a photo of a forest fire with visible flames"],
    "humo": [*FRASES["humo"], "a photo of a plume of smoke rising from a fire"],
    "fondo": [*FRASES["nube"], *FRASES["niebla"], *FRASES["otro"],
              "a photo of a bright sunset", "a photo of artificial lights at night"],
}


class CapaCLIP:
    def __init__(self, dispositivo="cpu"):
        self.dispositivo = dispositivo
        self.modelo, self.procesador = cargar_clip(dispositivo)
        # Compartimos los pesos congelados y preparamos una sola vez las descripciones.
        frases = [texto for grupo in TEXTOS.values() for texto in grupo]
        self.grupos = np.repeat(list(TEXTOS), [len(grupo) for grupo in TEXTOS.values()])
        tokens = self.procesador(text=frases, padding=True, return_tensors="pt").to(dispositivo)
        with torch.inference_mode():
            vectores = self.modelo.text_model(**tokens).pooler_output
            self.textos = normalize(self.modelo.text_projection(vectores), dim=-1)

    @torch.inference_mode()
    def puntuar(self, foto, cajas):
        """Conservamos la clase y las coordenadas y devolvemos una nueva puntuación por caja."""
        salida = []
        for inicio in range(0, len(cajas), 16):
            lote = cajas[inicio:inicio + 16]
            recortes = [foto.crop(ventana_recorte(caja[2:], *foto.size)) for caja in lote]
            try:
                pixeles = self.procesador(images=recortes, return_tensors="pt").to(self.dispositivo)
                vectores = self.modelo.vision_model(**pixeles).pooler_output
                imagenes = normalize(self.modelo.visual_projection(vectores), dim=-1)
                afinidades = (self.modelo.logit_scale.exp() * imagenes @ self.textos.T).cpu().numpy()
            finally:
                for recorte in recortes:
                    recorte.close()

            for (clase, confianza, *xyxy), afinidad in zip(lote, afinidades, strict=True):
                puntuacion = fusionar_clip_yolo11s(clase, confianza, afinidad, self.grupos)
                salida.append((clase, puntuacion, *xyxy))
        return salida


if __name__ == "__main__":
    import csv
    import json
    from pathlib import Path

    # Exportamos a la web los mismos textos congelados y cortes que utilizamos en el notebook.
    carpeta = Path(__file__).resolve().parent
    with (carpeta.parent / "resultados/clip_yolo11s/umbrales.csv").open(encoding="utf-8") as archivo:
        fila = next(f for f in csv.DictReader(archivo) if f["Método"] == "YOLO11s + CLIP")
    capa = CapaCLIP()
    datos = {"revision": REV_CLIP, "propuestas": 0.05, "umbrales": [float(fila[c]) for c in ("fuego", "humo")],
             "escala": capa.modelo.logit_scale.exp().item(), "grupos": capa.grupos.tolist(),
             "frases": [texto for grupo in TEXTOS.values() for texto in grupo],
             "vectores": capa.textos.cpu().numpy().round(7).astype(float).round(7).tolist()}
    (carpeta / "clip_yolo11s.json").write_text(json.dumps(datos, ensure_ascii=False, allow_nan=False), encoding="utf-8")
