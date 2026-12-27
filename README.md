# Web classifier

A React canvas UI for handwritten-digit classification. The browser sends the
28x28 normalized canvas pixels to a local Node server, which runs the ONNX model
with `onnxruntime-node`.

## Run locally

```sh
pnpm install
pnpm dev
```

Open the Vite URL printed in the terminal. The dev command starts the ONNX
inference server first and proxies `/api` requests to it.

`public/model/trying.onnx` is the inference-ready graph. The original ONNX model
in `mnist_web_model/trying.onnx` includes training-time random augmentation
operators that ONNX Runtime does not support; the public inference graph excludes
those augmentation nodes while retaining the classifier.
