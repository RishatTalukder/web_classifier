import React, { useEffect, useRef, useState } from 'react'

const App = () => {
  const imageSize = 28;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const contextRef = useRef<CanvasRenderingContext2D | null>(null);
  const inferenceRequestRef = useRef(0);
  const [isDrawing, setIsDrawing] = useState(false);
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [inferenceError, setInferenceError] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<number | null>(null);
  const [confidence, setConfidence] = useState<string | null>(null);

  // Wait for the Node inference server to load the ONNX model.
  useEffect(() => {
    let cancelled = false
    const checkServer = async () => {
      try {
        const response = await fetch('/api/health')
        if (!response.ok) {
          throw new Error(`Inference server returned ${response.status}`)
        }
        if (!cancelled) setLoading(false)
      } catch (cause) {
        if (!cancelled) {
          setError(cause instanceof Error ? cause.message : 'Could not connect to the inference server')
          setLoading(false)
        }
      }
    }

    void checkServer()
    return () => {
      cancelled = true
    }
  }, [])

  // Initialize the canvas after the inference server is ready.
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
    if (!canvasRef.current) return;

    const requestId = ++inferenceRequestRef.current;
    const canvas = canvasRef.current;
    const pixels = canvas.getContext('2d', { willReadFrequently: true })?.getImageData(
      0,
      0,
      canvas.width,
      canvas.height,
    )
    if (!pixels) return;

    const input: number[] = [];
    const scaleX = pixels.width / imageSize;
    const scaleY = pixels.height / imageSize;
    for (let y = 0; y < imageSize; y += 1) {
      const sourceY = y * scaleY;
      const y0 = Math.floor(sourceY);
      const y1 = Math.min(y0 + 1, pixels.height - 1);
      const yWeight = sourceY - y0;

      for (let x = 0; x < imageSize; x += 1) {
        const sourceX = x * scaleX;
        const x0 = Math.floor(sourceX);
        const x1 = Math.min(x0 + 1, pixels.width - 1);
        const xWeight = sourceX - x0;
        const topLeft = pixels.data[(y0 * pixels.width + x0) * 4];
        const topRight = pixels.data[(y0 * pixels.width + x1) * 4];
        const bottomLeft = pixels.data[(y1 * pixels.width + x0) * 4];
        const bottomRight = pixels.data[(y1 * pixels.width + x1) * 4];
        const top = topLeft + (topRight - topLeft) * xWeight;
        const bottom = bottomLeft + (bottomRight - bottomLeft) * xWeight;
        input.push((top + (bottom - top) * yWeight) / 255);
      }
    }

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input }),
      })
      const result: unknown = await response.json()
      if (!response.ok) {
        const message =
          typeof result === 'object' && result !== null && 'error' in result &&
          typeof result.error === 'string'
            ? result.error
            : `Inference request returned ${response.status}`
        throw new Error(message)
      }
      if (
        typeof result !== 'object' ||
        result === null ||
        !('prediction' in result) ||
        typeof result.prediction !== 'number' ||
        !('confidence' in result) ||
        typeof result.confidence !== 'number'
      ) {
        throw new Error('Inference server returned an invalid prediction')
      }
      if (requestId === inferenceRequestRef.current) {
        setPrediction(result.prediction);
        setConfidence((result.confidence * 100).toFixed(1));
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
