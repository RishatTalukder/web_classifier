# Browser-side ONNX integration

> A practical guide to how the app runs ONNX inference directly in the browser,
> why the model graph needs an inference-only copy, what changed, and how to
> troubleshoot the setup.

## Contents

- [Overview](#overview)
- [Why there are two ONNX files](#why-there-are-two-onnx-files)
- [How a prediction works](#how-a-prediction-works)
- [What changed](#what-changed)
- [Run and verify](#run-and-verify)
- [Troubleshooting](#troubleshooting)

## Overview

The app now uses **ONNX Runtime Web** with its WebAssembly execution provider.
The ONNX model is loaded and evaluated inside the user's browser. Vite is the
only server needed for local development; it serves the React files and model
file as static assets.

There is no prediction endpoint, no Node inference process, and no API proxy.
`onnxruntime-node` is for Node.js applications and depends on native Node
components, so it is the wrong runtime for a browser-only app. The browser
version, `onnxruntime-web`, includes a WebAssembly runtime that runs inference
on the client.

## Why there are two ONNX files

The original model is `mnist_web_model/trying.onnx`. Its graph has 188 nodes and
contains random rotation, translation, and zoom operations. These are training
time data augmentation. The graph contains a TensorFlow-specific
`StatelessRandomUniformV2` operation that ONNX Runtime does not implement.

Both the Node runtime and browser runtime reject the original graph with an
unsupported-operator error. Changing runtime packages alone cannot fix an
operator that the runtime does not support.

For inference, random augmentation is not needed: the classifier should receive
the drawn digit directly. The browser loads `public/model/trying.onnx`, an
inference-only version made from the original graph:

1. The original file in `mnist_web_model/trying.onnx` was left unchanged.
2. The first classifier reshape node was connected directly to the image input,
   bypassing the final random-zoom output.
3. Nodes and weights that were no longer needed to calculate the classifier
   output were removed.
4. The resulting graph was validated and run with ONNX Runtime.

The resulting graph has 80 nodes and keeps the classifier's trained weights.
It accepts a single normalized grayscale image with shape `[1, 28, 28, 1]` and
returns 10 class probabilities with shape `[1, 10]`. The probability with the
largest value is the digit prediction; that value is displayed as confidence.
This graph edit does not retrain the model or change its classifier weights.

> [!WARNING]
> The browser must load `public/model/trying.onnx`, not the original model.
> Replacing it with the original brings back the unsupported
> `StatelessRandomUniformV2` error.

### Recreate the inference-only graph

The `onnx` Python package is only needed if you want to regenerate the browser
model. It is not a runtime dependency. From the project root:

```sh
python3 -m pip install onnx
python3 - <<'PY'
import onnx

source = 'mnist_web_model/trying.onnx'
target = 'public/model/trying.onnx'
model = onnx.load(source)

# Bypass the last random-augmentation output and feed the image to the
# classifier's existing reshape node.
input_name = model.graph.input[0].name
boundary = next(
    node for node in model.graph.node
    if node.name == 'sequential_3_1/conv2d_5_1/BiasAdd__200'
)
boundary.input[0] = input_name

# Keep only graph nodes needed to calculate the declared model output.
producers = {
    output: node
    for node in model.graph.node
    for output in node.output
}
initializer_names = {item.name for item in model.graph.initializer}
required_nodes = set()
required_values = {output.name for output in model.graph.output}

while required_values:
    value = required_values.pop()
    node = producers.get(value)
    if node is None or id(node) in required_nodes:
        continue
    required_nodes.add(id(node))
    required_values.update(
        name for name in node.input
        if name and name not in initializer_names
    )

kept_nodes = [
    node for node in model.graph.node
    if id(node) in required_nodes
]
del model.graph.node[:]
model.graph.node.extend(kept_nodes)

used_initializers = {
    name for node in kept_nodes for name in node.input if name
}
kept_initializers = [
    item for item in model.graph.initializer
    if item.name in used_initializers
]
del model.graph.initializer[:]
model.graph.initializer.extend(kept_initializers)

onnx.checker.check_model(model)
onnx.save(model, target)
print(f'Saved {len(kept_nodes)} nodes to {target}')
PY
```

The boundary node name in this script belongs to this exact model. If using a
different model, inspect its graph and identify its classifier input instead
of assuming the same node or tensor shapes. Run both `onnx.checker` and a real
ONNX Runtime session afterward; a file that saves successfully may still
contain unsupported operators.

## How a prediction works

1. `src/App.tsx` draws white mouse/touch strokes on a 280x280 black canvas.
2. The browser resizes the canvas to 28x28 and normalizes the grayscale pixels
   to numbers from 0 to 1.
3. ONNX Runtime Web converts those 784 numbers to a float32 tensor of shape
   `[1, 28, 28, 1]`.
4. The browser runs the loaded model using the WebAssembly provider.
5. The app selects the highest of the 10 class scores and displays the digit
   and its confidence.

The canvas is black with white ink, so one color channel is enough to represent
each grayscale pixel. Request IDs prevent a slower, older prediction from
overwriting a newer one. Clearing the canvas invalidates requests that are
still pending.

The WASM provider is a browser-side CPU runtime. It does not require WebGPU or a
GPU. The user's browser downloads the approximately 2.9 MB ONNX model from the
Vite server on page load; subsequent drawing inference runs locally in that
browser. The ONNX Runtime WASM binary is another initial download; it is larger
than the model, so the first page load may take longer than later visits.

## What changed

| File | Change |
| --- | --- |
| `src/App.tsx` | Composes classifier status, drawing, and prediction components. |
| `src/features/digit-classifier/DrawingCanvas.tsx` | Owns canvas initialization, drawing events, and clearing. |
| `src/features/digit-classifier/PredictionDisplay.tsx` | Displays the predicted digit and confidence. |
| `src/features/digit-classifier/useDigitClassifier.ts` | Owns loading, prediction, error, and stale-request state. |
| `src/features/digit-classifier/model.ts` | Loads the ONNX session, prepares canvas pixels, and runs inference. |
| `public/model/trying.onnx` | Replaced with an inference-only copy that preserves classifier weights. |
| `package.json` | Removed `@tensorflow/tfjs` and added `onnxruntime-web`. |
| `pnpm-lock.yaml` | Updated by pnpm to match the dependency change. |
| `README.md` | Replaced Vite starter text with app run instructions. |
| `explanation.md` | Added this implementation and troubleshooting guide. |
| Legacy files | Removed unused TensorFlow.js/Keras model exports and unused `public/icons.svg`. |

### Why the code is split this way

- `App.tsx` is a small composition layer instead of containing canvas logic and
  model details.
- `DrawingCanvas.tsx` can be edited independently of ONNX Runtime or prediction
  display behavior.
- `model.ts` keeps runtime-specific code, model tensor shapes, preprocessing,
  and inference in one place.
- `useDigitClassifier.ts` connects the model service to React state and guards
  against stale predictions.
- `PredictionDisplay.tsx` keeps result formatting out of the app shell.

The original ONNX graph at `mnist_web_model/trying.onnx` remains as a source for
rebuilding the inference-ready ONNX file. `src/main.tsx` still mounts React and
did not need changes. No backend server, API handler, or Vite proxy was added.

### Files removed

These were old TensorFlow.js/Keras exports and were not loaded or referenced by
the ONNX browser app:

- `mnist_web_model/model.json`
- `mnist_web_model/model.weights.h5`
- `public/model/model.json`
- `public/model/group1-shard1of1.bin`
- `tfjs_model/model.json`
- `tfjs_model/group1-shard1of1.bin`
- `public/icons.svg` (the page uses `public/favicon.svg` instead)

The original `mnist_web_model/trying.onnx` was retained because it is the source
used to recreate `public/model/trying.onnx`. The active inference model and the
favicon were also retained.

## Run and verify

From the project root:

```sh
pnpm install
pnpm dev
```

Open the Vite URL printed in the terminal. Vite may pick a port other than 5173
if that port is already being used.

Run the available project checks:

```sh
pnpm build
pnpm lint
```

In browser developer tools, the Network panel should show a request for
`/model/trying.onnx`. There should be no `/api/health` or `/api/predict`
requests. Once the model finishes loading, the page should say **Model Ready**.
Draw on the canvas to see predictions, then use **Clear Canvas** to reset.

## Troubleshooting

### `No Op registered for StatelessRandomUniformV2`

The browser is loading the original training graph. Confirm the file at
`public/model/trying.onnx` is the inference-only copy. Do not copy the original
over it without removing or avoiding the unsupported training augmentation.
Changing the import from `onnxruntime-node` to `onnxruntime-web` does not by
itself remove unsupported model operators.

### The page reports that it could not load the ONNX model

- Check the browser Network panel for `/model/trying.onnx`. It should return
  HTTP 200, not 404.
- Visit `http://localhost:5173/model/trying.onnx` using the actual Vite port. A
  model download should begin or display binary data.
- Check the browser console for ONNX Runtime errors. An unsupported operator
  usually means the wrong graph was copied; a 404 means the file path or
  filename is wrong.
- Run `pnpm install` if the `onnxruntime-web` dependency is missing.

### The model loads but predictions fail

The model expects exactly 784 normalized grayscale values with tensor shape
`[1, 28, 28, 1]` and returns one row of 10 scores. If replacing the model,
check its input name, input shape, output name, and output shape. Preprocessing
and tensor layout in `src/features/digit-classifier/model.ts` must match the
model contract.

### `pnpm build` fails on ONNX Runtime Web or WASM

Use the browser entry point `onnxruntime-web/wasm` from the client app, not
`onnxruntime-node`. The WASM entry bundles the WebAssembly runtime for Vite. Run
`pnpm install` to restore the package, then retry `pnpm build`.

### Port 5173 is already in use

Vite automatically chooses another available port and prints it. Open the URL
shown in the terminal. This app does not reserve a separate API port.
