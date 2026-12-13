
import { AppUI } from "./ui.js";

document.addEventListener("DOMContentLoaded", () => {
    if (typeof ort !== "undefined") {
        ort.env.wasm.proxy = true;
        ort.env.wasm.numThreads = 1;
    }

    new AppUI();
});
