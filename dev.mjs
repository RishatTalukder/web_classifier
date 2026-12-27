import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'

const port = process.env.PORT ?? '3001'
const api = spawn(process.execPath, [fileURLToPath(new URL('./server.mjs', import.meta.url))], {
  stdio: ['inherit', 'pipe', 'inherit'],
  env: { ...process.env, PORT: port },
})
const viteBin = fileURLToPath(new URL('./node_modules/vite/bin/vite.js', import.meta.url))
let vite
let stopped = false
let viteStarted = false

function stop(exitCode) {
  if (stopped) return
  stopped = true
  process.exitCode = exitCode
  if (vite && vite.exitCode === null) vite.kill('SIGTERM')
  if (api.exitCode === null) api.kill('SIGTERM')
}

for (const child of [api]) {
  child.once('error', (error) => {
    console.error('Could not start ONNX inference server:', error)
    stop(1)
  })
  child.once('exit', (code) => {
    if (!stopped) stop(code ?? 1)
  })
}

process.once('SIGINT', () => stop(0))
process.once('SIGTERM', () => stop(0))

function startVite() {
  if (stopped || viteStarted) return
  viteStarted = true
  vite = spawn(process.execPath, [viteBin, '--host', '127.0.0.1'], { stdio: 'inherit' })
  vite.once('error', (error) => {
    console.error('Could not start Vite:', error)
    stop(1)
  })
  vite.once('exit', (code) => {
    if (!stopped) stop(code ?? 1)
  })
}

const apiOutput = createInterface({ input: api.stdout })
apiOutput.on('line', (line) => {
  console.log(line)
  if (line.startsWith('ONNX inference server ready at ')) startVite()
})
