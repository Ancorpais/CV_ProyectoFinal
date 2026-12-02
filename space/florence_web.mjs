import { AutoProcessor, Florence2ForConditionalGeneration, RawImage, env, pipeline }
    from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js";

const FLORENCE = "onnx-community/Florence-2-base-ft";
const REV_FLORENCE = "e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f";
const TAREA = "<DETAILED_CAPTION>";
env.allowLocalModels = false;
env.backends.onnx.wasm.numThreads = 1;
env.backends.onnx.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/";

let florence;
let traductor;

export async function describir(pixeles, ancho, alto) {
    // Descargamos los cuatro módulos cuantizados cuando se solicita la primera descripción.
    if (!florence) {
        florence = Promise.all([
            AutoProcessor.from_pretrained(FLORENCE, { revision: REV_FLORENCE }),
            Florence2ForConditionalGeneration.from_pretrained(FLORENCE, {
                revision: REV_FLORENCE, device: "wasm",
                dtype: { embed_tokens: "q8", vision_encoder: "q8", encoder_model: "q4", decoder_model_merged: "q4" },
            }),
        ]).catch(error => { florence = undefined; throw error; });
    }
    const [procesador, modelo] = await florence;
    const imagen = new RawImage(new Uint8ClampedArray(pixeles), ancho, alto, 3);
    const entradas = await procesador(imagen, TAREA);
    const ids = await modelo.generate({ ...entradas, max_new_tokens: 64, num_beams: 1, do_sample: false });
    const texto = procesador.batch_decode(ids, { skip_special_tokens: false })[0];
    return procesador.post_process_generation(texto, TAREA, imagen.size)[TAREA].trim();
}

export async function traducir(texto) {
    // Traducimos la salida de Florence y conservamos la frase inglesa para poder contrastarla.
    if (!traductor) {
        traductor = pipeline("translation", "Xenova/opus-mt-en-es", {
            revision: "4b002a4c7edd54a7ced58877258b87f7efd3f892", device: "wasm", dtype: "q8",
        }).catch(error => { traductor = undefined; throw error; });
    }
    const traducirTexto = await traductor;
    const [resultado] = await traducirTexto(texto, { max_new_tokens: 96, num_beams: 1, do_sample: false });
    return resultado.translation_text.trim();
}
