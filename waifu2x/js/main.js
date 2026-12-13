
import { AppUI } from "./ui.js";

// Endereço dos modelos oficiais
const MODEL_BASE = "https://unlimited.waifu2x.net/models/";

// Redireciona os caminhos dos modelos
// para o endereço oficial do Waifu2x.
const originalFetch = window.fetch.bind(window);

window.fetch = function (input, init) {
    const requestUrl =
        typeof input === "string"
            ? input
            : input && input.url;

    if (
        typeof requestUrl === "string" &&
        requestUrl.startsWith("models/")
    ) {
        input = new URL(requestUrl, MODEL_BASE).href;
    }

    return originalFetch(input, init);
};

document.addEventListener("DOMContentLoaded", () => {
    if (typeof ort !== "undefined") {
        ort.env.wasm.proxy = false;
        ort.env.wasm.numThreads = 1;
    }

    new AppUI();
});
