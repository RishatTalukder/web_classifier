import { createServer } from 'node:http'
import { fileURLToPath } from 'node:url'
import * as ort from 'onnxruntime-node'

const modelPath = fileURLToPath(new URL('./public/model/trying.onnx', import.meta.url))
const session = await ort.InferenceSession.create(modelPath)
const inputName = session.inputNames[0]
const outputName = session.outputNames[0]
const imageSize = 28
const inputLength = imageSize * imageSize

if (session.inputNames.length !== 1 || session.outputNames.length !== 1) {
  throw new Error('Expected the ONNX model to have one input and one output')
}

class RequestError extends Error {
  constructor(status, message) {
    super(message)
    this.status = status
  }
}

function sendJson(response, status, body) {
  response.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' })
  response.end(JSON.stringify(body))
}

async function readJson(request) {
  const chunks = []
  let length = 0
  for await (const chunk of request) {
    length += chunk.length
    if (length > 32 * 1024) throw new RequestError(413, 'Request body is too large')
    chunks.push(chunk)
  }

  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'))
  } catch {
    throw new RequestError(400, 'Request body must be valid JSON')
  }
}

async function handleRequest(request, response) {
  const url = new URL(request.url ?? '/', 'http://127.0.0.1')
  if (url.pathname === '/api/health' && request.method === 'GET') {
    sendJson(response, 200, { status: 'ready' })
    return
  }
  if (url.pathname !== '/api/predict' || request.method !== 'POST') {
    sendJson(response, 404, { error: 'Not found' })
    return
  }

  const body = await readJson(request)
  if (
    typeof body !== 'object' ||
    body === null ||
    !('input' in body) ||
    !Array.isArray(body.input) ||
    body.input.length !== inputLength ||
    !body.input.every((value) => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1)
  ) {
    throw new RequestError(400, `Expected ${inputLength} normalized pixel values`)
  }

  const input = new ort.Tensor('float32', Float32Array.from(body.input), [1, imageSize, imageSize, 1])
  const outputs = await session.run({ [inputName]: input })
  const scores = outputs[outputName]
  if (!scores || scores.dims.length !== 2 || scores.dims[0] !== 1 || scores.dims[1] !== 10) {
    throw new Error('ONNX model returned an unexpected output shape')
  }

  let prediction = 0
  for (let i = 1; i < scores.data.length; i += 1) {
    if (scores.data[i] > scores.data[prediction]) prediction = i
  }
  sendJson(response, 200, { prediction, confidence: scores.data[prediction] })
}

const server = createServer((request, response) => {
  void handleRequest(request, response).catch((error) => {
    if (error instanceof RequestError) {
      sendJson(response, error.status, { error: error.message })
      return
    }
    console.error('ONNX inference request failed:', error)
    sendJson(response, 500, { error: 'ONNX inference failed' })
  })
})

const port = Number(process.env.PORT ?? 3001)
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error(`Invalid inference server port: ${process.env.PORT}`)
}

await new Promise((resolve, reject) => {
  server.once('error', reject)
  server.listen(port, '127.0.0.1', () => {
    server.off('error', reject)
    console.log(`ONNX inference server ready at http://127.0.0.1:${port}`)
    resolve()
  })
})

function shutdown() {
  server.close(() => {
    void session.release().catch((error) => {
      console.error('Could not release ONNX model session:', error)
      process.exitCode = 1
    })
  })
}

process.once('SIGINT', shutdown)
process.once('SIGTERM', shutdown)
