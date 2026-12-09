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

export async function probabilidades(pixeles, ancho, alto) {
    // Probabilidad de cada frase para un recorte, como clip_recortes() en Python.
    const [procesador, modelo, frases] = await cargar();
    const imagen = new RawImage(new Uint8ClampedArray(pixeles), ancho, alto, 3);
    const { image_embeds } = await modelo(await procesador(imagen));
    const vector = Array.from(image_embeds.data);
    const norma = Math.hypot(...vector);
    const logits = frases.vectores.map(fila => frases.escala * fila.reduce((s, v, i) => s + v * vector[i] / norma, 0));
    const maximo = Math.max(...logits);
    const exps = logits.map(l => Math.exp(l - maximo));
    const suma = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => e / suma);
}
