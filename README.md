# Web classifier

A React canvas app that classifies handwritten digits with an ONNX model running
directly in the browser via ONNX Runtime Web and WebAssembly. No inference API
or separate Node server is needed.

## Run locally

```sh
pnpm install
pnpm dev
```

Open the Vite URL printed in the terminal, then draw a digit on the canvas.

`public/model/trying.onnx` is the inference-ready graph downloaded by the
browser. The original model is kept at `mnist_web_model/trying.onnx`.
