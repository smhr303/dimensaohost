/*
 * Dimensão Fácil - worker de ampliação com IA
 * Modelo: Real-ESRGAN AnimeVideo v3 (BSD-3-Clause)
 * Motor: ONNX Runtime Web (MIT)
 */
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs";

const MODEL_URL = "https://huggingface.co/skillsafe-ai/realesr-animevideov3/resolve/185e9142d439d17e3fb99395600fb7d08af09de5/model.onnx";
const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
let sessionPromise = null;

function sendStatus(message) {
  self.postMessage({ type: "status", message });
}

async function createSession() {
  if (sessionPromise) return sessionPromise;

  sessionPromise = (async () => {
    ort.env.wasm.wasmPaths = ORT_BASE;
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = "error";

    sendStatus("Baixando e preparando o modelo de inteligência artificial. Na primeira vez pode levar um pouco...");

    try {
      if (self.navigator && self.navigator.gpu) {
        sendStatus("Inicializando a aceleração gráfica (WebGPU)...");
        return await ort.InferenceSession.create(MODEL_URL, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all"
        });
      }
      throw new Error("WebGPU indisponível; usando CPU.");
    } catch (gpuError) {
      sendStatus("Aceleração gráfica indisponível. Preparando o modo compatível por CPU...");
      return await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all"
      });
    }
  })();

  try {
    return await sessionPromise;
  } catch (error) {
    sessionPromise = null;
    throw error;
  }
}

function makeTensor(rgba, width, height) {
  const plane = width * height;
  const chw = new Float32Array(plane * 3);

  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    chw[i] = rgba[p] / 255;
    chw[plane + i] = rgba[p + 1] / 255;
    chw[plane * 2 + i] = rgba[p + 2] / 255;
  }

  return new ort.Tensor("float32", chw, [1, 3, height, width]);
}

self.onmessage = async (event) => {
  const data = event.data || {};
  if (data.type !== "upscale") return;

  try {
    const width = Number(data.width);
    const height = Number(data.height);

    if (!width || !height || width * height > 500000) {
      throw new Error("Dimensões não permitidas para o processamento com IA.");
    }

    sendStatus("Carregando o modelo de IA...");
    const session = await createSession();

    const paddedWidth = Math.ceil(width / 4) * 4;
    const paddedHeight = Math.ceil(height / 4) * 4;

    const input = new Uint8ClampedArray(data.buffer);
    const padded = new Uint8ClampedArray(paddedWidth * paddedHeight * 4);

    for (let y = 0; y < paddedHeight; y++) {
      const sy = Math.min(y, height - 1);

      for (let x = 0; x < paddedWidth; x++) {
        const sx = Math.min(x, width - 1);
        const src = (sy * width + sx) * 4;
        const dst = (y * paddedWidth + x) * 4;

        padded[dst] = input[src];
        padded[dst + 1] = input[src + 1];
        padded[dst + 2] = input[src + 2];
        padded[dst + 3] = 255;
      }
    }

    sendStatus("A IA está analisando e reconstruindo os detalhes da imagem. Isso pode levar alguns minutos...");

    const tensor = makeTensor(padded, paddedWidth, paddedHeight);
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];

    const results = await session.run({
      [inputName]: tensor
    });

    const output = results[outputName];
    const outHeight = output.dims[2];
    const outWidth = output.dims[3];

    const expectedWidth = width * 4;
    const expectedHeight = height * 4;

    if (outWidth < expectedWidth || outHeight < expectedHeight) {
      throw new Error("O modelo retornou dimensões inesperadas. Tente novamente.");
    }

    const values = output.data;
    const out = new Uint8ClampedArray(expectedWidth * expectedHeight * 4);
    const outPlane = outWidth * outHeight;

    for (let y = 0; y < expectedHeight; y++) {
      for (let x = 0; x < expectedWidth; x++) {
        const src = y * outWidth + x;
        const dst = (y * expectedWidth + x) * 4;

        out[dst] = Math.max(0, Math.min(255, Math.round(values[src] * 255)));
        out[dst + 1] = Math.max(0, Math.min(255, Math.round(values[outPlane + src] * 255)));
        out[dst + 2] = Math.max(0, Math.min(255, Math.round(values[outPlane * 2 + src] * 255)));
        out[dst + 3] = 255;
      }
    }

    self.postMessage({
      type: "result",
      width: expectedWidth,
      height: expectedHeight,
      buffer: out.buffer
    }, [out.buffer]);

  } catch (error) {
    self.postMessage({
      type: "error",
      message: error && error.message
        ? error.message
        : "Falha no processamento com IA."
    });
  }
};