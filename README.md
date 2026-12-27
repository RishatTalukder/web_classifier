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
browser. The original ONNX graph is kept at `mnist_web_model/trying.onnx`.

## Project structure

```text
src/
  App.tsx
  main.tsx
  features/
    digit-classifier/
      DrawingCanvas.tsx
      PredictionDisplay.tsx
      model.ts
      useDigitClassifier.ts
public/
  model/
    trying.onnx
```

- `App.tsx` composes the feature and displays model status.
- `DrawingCanvas.tsx` owns canvas setup, mouse/touch drawing, and clearing.
- `useDigitClassifier.ts` owns model-loading and prediction UI state.
- `model.ts` loads ONNX Runtime Web and handles pixel preprocessing/inference.
- `PredictionDisplay.tsx` renders the predicted digit and confidence.
