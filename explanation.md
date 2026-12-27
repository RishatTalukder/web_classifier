# ONNX Model Integration

> A practical guide to the ONNX integration: what changed, why it changed, how
> prediction works, and how to diagnose similar issues later.

## Contents

- [What the app does now](#what-the-app-does-now)
- [Why the original ONNX needed adjustment](#why-the-original-onnx-needed-adjustment)
  - [Repeating the graph preparation](#repeating-the-graph-preparation)
- [How a prediction works](#how-a-prediction-works)
- [File-by-file changes](#file-by-file-changes)
- [Running and validating](#running-and-validating)
- [Troubleshooting](#troubleshooting)

## What the app does now

The app still shows the same React page and drawing canvas. You can draw with a
mouse or touch, see a digit prediction while drawing, and clear the canvas.
Inference now runs in a Node.js process using `onnxruntime-node`, rather than in
the browser using TensorFlow.js.

> [!IMPORTANT]
> `onnxruntime-node` uses Node/native code and cannot run inside a browser page.
> The React page sends prepared pixels to a local Node API, which loads the
> model once and runs each prediction.

## Why the original ONNX needed adjustment

The original ONNX file is `mnist_web_model/trying.onnx`. It could not be loaded
by ONNX Runtime. The important error was:

```text
No Op registered for StatelessRandomUniformV2 with domain_version of 15
```

The graph included random rotation, random translation, and random zoom
operations. Those are data-augmentation operations normally used while training
a model. They were included in this exported graph, but ONNX Runtime does not
implement the TensorFlow-specific random operator used there. Merely changing
the React import or installing ONNX Runtime would not fix this: the runtime
rejects the graph before it can predict.

For normal inference, the classifier should receive the drawn digit directly.
It should not randomly rotate, translate, or zoom it on every prediction. I
therefore made an inference-ready copy at `public/model/trying.onnx`:

1. Kept the original ONNX file in `mnist_web_model/trying.onnx` unchanged.
2. Connected the classifier's first reshape node,
   `sequential_3_1/conv2d_5_1/BiasAdd__200`, directly to the model input instead
   of the last random-zoom output.
3. Removed nodes and weights that no longer contributed to the classifier
   output.
4. Checked the graph and ran it with `onnxruntime-node`.

The source graph had 188 nodes. The inference graph has 80 nodes and retains the
classifier weights. Its input is a batch of one 28x28 grayscale image with shape
`[1, 28, 28, 1]`; its output is 10 class probabilities with shape `[1, 10]`.
The model returns probabilities (they sum to approximately 1), so the server
uses the highest score as the predicted digit and confidence.

> [!NOTE]
> This did not retrain the model or change its classifier weights. It removed
> only the random training-time transformations that prevented ONNX Runtime
> from loading the graph.

Do not point the server at the original file unless it has first been exported
or prepared as an inference graph; otherwise the unsupported-operator error
will return.

### Repeating the graph preparation

The Python `onnx` package was used as a one-time graph-editing utility. It is
not a runtime dependency of the app. If you need to repeat the same preparation
from the project root, install it for your Python environment and run:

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

# Keep only nodes needed to calculate the declared model outputs.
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

This script depends on the exact node name in this particular model. If a
different model is used, inspect its graph and identify the classifier boundary
instead of assuming this name or these shapes. Always run `onnx.checker` and
create a real ONNX Runtime session afterward; a graph that can be saved is not
necessarily a graph the runtime can execute.

## How a prediction works

1. **Draw:** `src/App.tsx` draws white strokes on a 280x280 black canvas.
2. **Prepare pixels:** The browser scales the canvas to 28x28 and normalizes
   each pixel to a number from 0 to 1.
3. **Send request:** The browser sends exactly 784 numbers to
   `POST /api/predict`.
4. **Forward request:** During development, Vite forwards `/api` to the Node
   server on port 3001.
5. **Run model:** `server.mjs` validates the data, makes a float32 tensor with
   shape `[1, 28, 28, 1]`, and runs the loaded model.
6. **Return result:** The server selects the largest of the 10 class
   probabilities and returns JSON like:

   ```json
   {"prediction": 1, "confidence": 0.9997}
   ```

7. **Display result:** React shows the digit and confidence percentage. Request
   IDs stop an older, slower response from replacing a newer prediction.
   Clearing the canvas also invalidates pending responses.

The canvas pixels are grayscale because the drawing uses black and white ink.
The browser samples the red channel and uses bilinear interpolation to resize
the image, matching the previous TensorFlow.js preprocessing as closely as
possible without retaining TensorFlow.js.

## File-by-file changes

| File | Change |
| --- | --- |
| `src/App.tsx` | Replaced browser TensorFlow.js inference with API requests; kept the drawing UI. |
| `server.mjs` | New Node API that loads the ONNX model and predicts digits. |
| `dev.mjs` | New launcher that starts the API before Vite. |
| `vite.config.ts` | Added the `/api` development proxy. |
| `package.json` | Removed TensorFlow.js, added ONNX Runtime Node, and updated `pnpm dev`. |
| `pnpm-lock.yaml` | Regenerated dependency lockfile. |
| `public/model/trying.onnx` | Replaced with the inference-ready graph. |
| `README.md` | Replaced starter-template text with project run instructions. |
| `explanation.md` | This integration and troubleshooting guide. |

### `src/App.tsx`

- Removed the TensorFlow.js import, GraphModel state, model download, warm-up
  prediction, and TensorFlow tensor operations.
- Added a `/api/health` check. The canvas appears only after the Node server has
  successfully loaded the model. If the API is unreachable, the page displays
  an error instead of remaining stuck on "Loading model...".
- Replaced TensorFlow.js image resizing and inference with browser-side pixel
  preparation and a `POST /api/predict` request.
- Kept the canvas size, black background, white stroke, mouse/touch drawing,
  live predictions, confidence display, and clear button.
- Added visible prediction-request errors and protection against stale async
  responses.

### `server.mjs` - new file

- Loads `public/model/trying.onnx` once with `onnxruntime-node` when the server
  starts. If the model cannot load, startup fails and the error is visible in
  the terminal.
- Provides `GET /api/health` for the page and dev launcher to check readiness.
- Provides `POST /api/predict` for inference.
- Limits request-body size and checks that the request contains 784 finite,
  normalized pixel values from 0 to 1.
- Checks the model's output shape is `[1, 10]`, then returns the winning class
  and confidence.
- Uses Node's built-in HTTP server; no Express server or extra web framework
  was needed. It listens on `127.0.0.1:3001` by default.

### `dev.mjs` - new file

- Starts the ONNX API process first.
- Waits for the API's explicit "ready" message before starting Vite. This avoids
  the page trying to check health before the model has loaded.
- Starts both processes from the single `pnpm dev` command.
- Stops both processes when the dev command exits or receives Ctrl+C.

### `vite.config.ts`

- Adds a development proxy so browser requests to `/api/...` are forwarded to
  the Node API instead of being treated as frontend routes.
- Uses port 3001 by default. If `PORT` is set, both the Node process and proxy
  use that port.

### `package.json`

- Changed `pnpm dev` from running Vite alone to running `node dev.mjs`, which
  starts both the API and Vite.
- Removed `@tensorflow/tfjs` from the application dependencies.
- Added `onnxruntime-node` as a direct dependency because the Node API imports
  it.

### `pnpm-lock.yaml`

- Updated by pnpm to match `package.json`. TensorFlow.js and its now-unneeded
  dependency tree were removed; ONNX Runtime Node and its dependencies were
  recorded.
- Do not edit this file by hand. Use `pnpm add` or `pnpm remove` so it stays
  consistent with the package manifest.

### `public/model/trying.onnx` - updated model

- Contains the same classifier weights as the source ONNX model, with the
  unsupported and unnecessary random augmentation portion removed.
- The API loads this file. The source under `mnist_web_model/` was not changed.

### `README.md` - rewritten

- Replaced the unused Vite starter-template text with the app's run instructions
  and a note about the inference-ready ONNX graph.

### Files intentionally unchanged

- `mnist_web_model/trying.onnx` remains the original source model.
- `src/main.tsx` still mounts the React app and did not need changes.
- The old TensorFlow.js model JSON and weight files were not deleted. They are no
  longer referenced by the app, but were left in place rather than removing
  unrelated model artifacts.

## Running and validating

From the project root:

```sh
pnpm install
pnpm dev
```

Wait for both messages: the ONNX API says it is ready, then Vite prints the web
URL. Open the Vite URL, draw on the canvas, and click "Clear Canvas" to reset.
Vite normally uses port 5173; if that port is already occupied, it automatically
selects another available port. During the integration check, port 5173 was
already in use, so Vite served the app at `http://127.0.0.1:5174/`.

### Check the API

```sh
curl http://127.0.0.1:3001/api/health
```

It should return `{"status":"ready"}`. To send a zero-filled test image:

```sh
node -e "fetch('http://127.0.0.1:3001/api/predict',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({input:Array(784).fill(0)})}).then(async r=>console.log(r.status,await r.text()))"
```

### Run code checks

```sh
pnpm build
pnpm lint
```

The integration was checked with both commands, an ONNX Runtime inference test
that verified the `[1, 10]` output and probability sum, an HTTP health and
prediction request through Vite, and a browser drawing/clear test.

## Troubleshooting

### `No Op registered for StatelessRandomUniformV2`

This means the server is trying to load the original graph that contains
training-time random augmentation. Confirm that `server.mjs` points to
`public/model/trying.onnx`, not `mnist_web_model/trying.onnx`. If the ONNX model
was replaced, inspect its operations and either export it in inference mode
without training augmentation or prepare an inference-only graph as described
above. Installing a different JavaScript import does not make an unsupported
ONNX operation supported.

### The page cannot connect or stays on "Loading model..."

- Check the terminal where `pnpm dev` is running. The API must print that it is
  ready before Vite starts.
- Check `http://127.0.0.1:3001/api/health`.
- If the API failed to load the model or cannot bind its port, fix that terminal
  error first, then restart `pnpm dev`.
- The page's `/api/health` request goes through Vite's proxy. Do not open the
  built static page directly from disk; it needs the API.

### API port 3001 is already in use

The default API port is 3001. You can choose another port for both processes:

```sh
PORT=3002 pnpm dev
```

The Vite proxy reads the same `PORT` value. On Windows, set the `PORT`
environment variable using the syntax supported by your shell.

### Frontend port 5173 is in use

This is separate from the model/API port. Vite will try the next available
frontend port and print the actual URL. Open that printed URL; do not assume it
must be 5173.

### Native-module or binary-loading error

`onnxruntime-node` includes native runtime components. Install dependencies with
`pnpm install`. If pnpm reports that the package's install/build scripts were
blocked and ONNX Runtime cannot load its native component, use pnpm's
`pnpm approve-builds` flow to approve `onnxruntime-node`, then reinstall as
directed by pnpm. This is a different problem from an unsupported ONNX
operator.

### The prediction endpoint rejects a request

It expects JSON shaped like `{"input":[...]}` with exactly 784 finite numbers.
Every value must be between 0 and 1. A different input size, normalization, or
tensor layout requires matching changes in both `src/App.tsx` and `server.mjs`.
The current model output check expects one row with 10 class scores.

### `pnpm preview` does not predict

`pnpm preview` serves the built frontend, but it does not start the Node API.
The supported local workflow is `pnpm dev`. For a production deployment, host
the frontend and Node inference API together or configure the production web
server to forward `/api` to the Node API.

