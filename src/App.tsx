import React, { useEffect, useRef, useState } from 'react'
import * as ort from 'onnxruntime-web/wasm'

let modelSessionPromise: Promise<ort.InferenceSession> | null = null

const loadModelSession = () => {
  if (!modelSessionPromise) {
    modelSessionPromise = ort.InferenceSession.create('/model/trying.onnx', {
      executionProviders: ['wasm'],
    }).catch((cause: unknown) => {
      modelSessionPromise = null
      throw cause
    })
  }
  return modelSessionPromise
}

const App = () => {
  const imageSize = 28;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const contextRef = useRef<CanvasRenderingContext2D | null>(null);
  const resizeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const modelRef = useRef<ort.InferenceSession | null>(null);
  const inferenceRequestRef = useRef(0);
  const [isDrawing, setIsDrawing] = useState(false);
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [inferenceError, setInferenceError] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<number | null>(null);
  const [confidence, setConfidence] = useState<string | null>(null);

  // Load the ONNX model in the browser with the WebAssembly execution provider.
  useEffect(() => {
    let cancelled = false

    const loadModel = async () => {
      try {
        const session = await loadModelSession()
        if (cancelled) return
        modelRef.current = session
        setLoading(false)
      } catch (cause) {
        if (!cancelled) {
          setError(cause instanceof Error ? cause.message : 'Could not load the ONNX model')
          setLoading(false)
        }
      }
    }

    void loadModel()
    return () => {
      cancelled = true
    }
  }, [])

  // Initialize the canvas once the model has loaded.
  useEffect(() => {
    if (loading || error || !canvasRef.current) return;
    const canvas = canvasRef.current;
    canvas.width = 280;
    canvas.height = 280;

    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) return;

    context.fillStyle = "black";
    context.fillRect(0, 0, canvas.width, canvas.height);

    context.lineCap = "round";
    context.lineJoin = "round";
    context.strokeStyle = "white";
    context.lineWidth = 16; // Thick stroke matches MNIST data properties

    contextRef.current = context;
  }, [loading, error]);

  const startDrawing = (e: React.MouseEvent | React.TouchEvent) => {
    e.preventDefault();
    const { offsetX, offsetY } = getCoords(e);
    contextRef.current?.beginPath();
    contextRef.current?.moveTo(offsetX, offsetY);
    setIsDrawing(true);
  };

  const draw = (e: React.MouseEvent | React.TouchEvent) => {
    if (!isDrawing || !contextRef.current) return;
    e.preventDefault();
    const { offsetX, offsetY } = getCoords(e);
    contextRef.current.lineTo(offsetX, offsetY);
    contextRef.current.stroke();

    void runInference();
  };

  const stopDrawing = () => {
    contextRef.current?.closePath();
    setIsDrawing(false);
  };

  const getCoords = (e: React.MouseEvent | React.TouchEvent) => {
    if ('touches' in e.nativeEvent) {
      const rect = canvasRef.current!.getBoundingClientRect();
      return {
        offsetX: e.nativeEvent.touches[0].clientX - rect.left,
        offsetY: e.nativeEvent.touches[0].clientY - rect.top
      };
    }
    const mouseEvent = e as React.MouseEvent;
    return { offsetX: mouseEvent.nativeEvent.offsetX, offsetY: mouseEvent.nativeEvent.offsetY };
  };

  const clearCanvas = () => {
    if (!canvasRef.current || !contextRef.current) return;
    contextRef.current.fillStyle = "black";
    contextRef.current.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    inferenceRequestRef.current += 1;
    setPrediction(null);
    setConfidence(null);
    setInferenceError(null);
  };

  const runInference = async () => {
    const model = modelRef.current;
    const canvas = canvasRef.current;
    if (!model || !canvas) return;

    const requestId = ++inferenceRequestRef.current;
    const resizeCanvas = resizeCanvasRef.current ?? document.createElement('canvas');
    resizeCanvasRef.current = resizeCanvas;
    resizeCanvas.width = imageSize;
    resizeCanvas.height = imageSize;

    const resizeContext = resizeCanvas.getContext('2d', { willReadFrequently: true });
    if (!resizeContext) {
      setInferenceError('Could not prepare the drawing for prediction')
      return;
    }
    resizeContext.imageSmoothingEnabled = true;
    resizeContext.drawImage(canvas, 0, 0, imageSize, imageSize);
    const pixels = resizeContext.getImageData(0, 0, imageSize, imageSize);
    const inputData = new Float32Array(imageSize * imageSize);
    for (let i = 0; i < inputData.length; i += 1) {
      inputData[i] = pixels.data[i * 4] / 255;
    }

    try {
      const input = new ort.Tensor('float32', inputData, [1, imageSize, imageSize, 1]);
      const outputs = await model.run({ [model.inputNames[0]]: input });
      const scores = outputs[model.outputNames[0]];
      if (!scores || scores.dims.length !== 2 || scores.dims[0] !== 1 || scores.dims[1] !== 10) {
        throw new Error('ONNX model returned an unexpected output shape')
      }
      const scoreValues = scores.data;
      if (!(scoreValues instanceof Float32Array)) {
        throw new Error('ONNX model returned scores that are not float32')
      }

      let highestScoreIndex = 0;
      for (let i = 1; i < scoreValues.length; i += 1) {
        if (scoreValues[i] > scoreValues[highestScoreIndex]) highestScoreIndex = i;
      }
      if (requestId === inferenceRequestRef.current) {
        setPrediction(highestScoreIndex);
        setConfidence((scoreValues[highestScoreIndex] * 100).toFixed(1));
        setInferenceError(null);
      }
    } catch (cause) {
      if (requestId === inferenceRequestRef.current) {
        setInferenceError(cause instanceof Error ? cause.message : 'Prediction failed')
      }
    }
  };

  return (
    <div style={{ textAlign: 'center', fontFamily: 'sans-serif', padding: '20px' }}>
      <h1>Life is a Race</h1>
      {loading ? (
        <p>Loading model...</p>
      ) : error ? (
        <p role="alert">Could not load the ONNX model: {error}</p>
      ) : (
        <p>✅ Model Ready! Draw below.</p>
      )}

      {!loading && !error && (
        <>
          <div style={{ display: 'inline-block', border: '2px solid #333', borderRadius: '8px', overflow: 'hidden' }}>
            <canvas
              ref={canvasRef}
              onMouseDown={startDrawing}
              onMouseMove={draw}
              onMouseUp={stopDrawing}
              onMouseLeave={stopDrawing}
              onTouchStart={startDrawing}
              onTouchMove={draw}
              onTouchEnd={stopDrawing}
              style={{ cursor: 'crosshair', display: 'block', touchAction: 'none' }}
            />
          </div>

          <div style={{ margin: '15px' }}>
            <button onClick={clearCanvas} style={{ padding: '10px 20px', fontSize: '16px', cursor: 'pointer' }}>
              Clear Canvas
            </button>
          </div>

          {inferenceError && <p role="alert">{inferenceError}</p>}

          {prediction !== null && (
            <div style={{ marginTop: '20px', fontSize: '24px' }}>
              <strong>Prediction: {prediction}</strong>
              <div style={{ fontSize: '16px', color: '#666', marginTop: '5px' }}>
                Confidence: {confidence}%
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}

export default App
