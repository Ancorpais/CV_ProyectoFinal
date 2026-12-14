import { AutoProcessor, CLIPVisionModelWithProjection, RawImage, env }
    from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js";

// Misma red que la demo local (openai/clip-vit-base-patch32), exportada a ONNX por Xenova.
const CLIP = "Xenova/clip-vit-base-patch32";
const REV_CLIP = "6b7c523703ae26e39be4b03774966f8571c7f523";
env.allowLocalModels = false;
env.backends.onnx.wasm.numThreads = 1;
env.backends.onnx.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/";

let clip;

async function cargar() {
    // Solo descargamos la parte visual cuantizada a 4 bits (unos 64 MB); los vectores de las frases vienen calculados.
    // Con 8 bits (q8) las probabilidades se alejaban de las de PyTorch; con q4 quedan a menos de 0,03 en nuestras pruebas.
    if (!clip) {
        clip = Promise.all([
            AutoProcessor.from_pretrained(CLIP, { revision: REV_CLIP }),
            CLIPVisionModelWithProjection.from_pretrained(CLIP, { revision: REV_CLIP, device: "wasm", dtype: "q4" }),
            fetch(new URL("./clip_frases.json", import.meta.url)).then(r => {
                if (!r.ok) throw new Error(`No pudimos leer clip_frases.json (${r.status})`);
                return r.json();
            }),
        ]).catch(error => { clip = undefined; throw error; });
    }
    return clip;
}

export async function vectorVisual(pixeles, ancho, alto) {
    // Reutilizamos el mismo encoder visual para las dos variantes que consultan CLIP.
    const [procesador, modelo] = await cargar();
    const imagen = new RawImage(new Uint8ClampedArray(pixeles), ancho, alto, 3);
    const { image_embeds } = await modelo(await procesador(imagen));
    const vector = Array.from(image_embeds.data);
    const norma = Math.hypot(...vector);
    return vector.map(v => v / norma);
}

export async function probabilidades(pixeles, ancho, alto) {
    const [, , frases] = await cargar();
    const vector = await vectorVisual(pixeles, ancho, alto);
    const logits = frases.vectores.map(fila => frases.escala * fila.reduce((s, v, i) => s + v * vector[i], 0));
    const maximo = Math.max(...logits);
    const exps = logits.map(l => Math.exp(l - maximo));
    const suma = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => e / suma);
}
