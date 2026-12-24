import { useEffect, useRef, useState } from 'react'

const LIP_SECONDS = 8
const EMPTY = { lines: [], notes: [], summary: '', lips: '', seconds: 0, level: 0 }

async function openDevices() {
  const audio = { channelCount: 1 }
  try {
    return await navigator.mediaDevices.getUserMedia({ audio, video: { height: { ideal: 720 } } })
  } catch {
    return navigator.mediaDevices.getUserMedia({ audio }) // no camera, or it was refused
  }
}

function explain(error) {
  if (error.name === 'NotAllowedError') return 'Microphone access is blocked. Allow it for this page in your browser, then press Start.'
  if (error.name === 'NotFoundError') return 'No microphone found. Connect one, then press Start.'
  return `Could not start: ${error.message}`
}

/** status: idle, starting, live, finishing or done */
export function useLive() {
  const [status, setStatus] = useState('idle')
  const [stream, setStream] = useState(null)
  const [reading, setReading] = useState(false)
  const [data, setData] = useState(EMPTY)
  const session = useRef(null)

  const patch = (change) => setData((old) => ({ ...old, ...change(old) }))
  const note = (text) => patch((old) => ({ notes: [...old.notes, text] }))

  function closeDevices() {
    const { media, context } = session.current ?? {}
    media?.getTracks().forEach((track) => track.stop())
    if (context && context.state !== 'closed') context.close()
    setStream(null)
  }

  function end(current) {
    if (session.current !== current) return
    closeDevices()
    session.current = null
    setStatus('done')
  }

  useEffect(() => () => {
    session.current?.socket?.close()
    closeDevices()
  }, [])

  async function start() {
    const current = {}
    session.current = current
    setData(EMPTY)
    setStatus('starting')
    try {
      current.media = await openDevices()
      setStream(current.media)
      current.context = new AudioContext({ sampleRate: 16000 })
      await current.context.audioWorklet.addModule('/capture.js')
    } catch (error) {
      note(explain(error))
      return end(current)
    }

    const socket = new WebSocket(`${location.origin.replace('http', 'ws')}/ws`)
    current.socket = socket
    let sent = 0

    function listen() {
      const capture = new AudioWorkletNode(current.context, 'capture')
      capture.port.onmessage = ({ data: block }) => {
        if (current.stopped || socket.readyState !== WebSocket.OPEN) return
        socket.send(block)
        sent += block.length
        let power = 0
        for (const sample of block) power += (sample / 32768) ** 2
        const level = Math.min(1, Math.sqrt(power / block.length) * 6)
        patch(() => ({ seconds: sent / 16000, level }))
      }
      current.context.createMediaStreamSource(current.media).connect(capture)
      setStatus('live')
    }

    socket.onmessage = ({ data: raw }) => {
      const message = JSON.parse(raw)
      if (message.type === 'ready') listen()
      if (message.type === 'line') patch((old) => ({ lines: [...old.lines, message] }))
      if (message.type === 'note') note(message.text)
      if (message.type === 'summary') patch(() => ({ summary: message.text }))
      if (message.type === 'done') current.finished = true
    }
    socket.onclose = () => {
      if (!current.finished && session.current === current) {
        note('Lost the connection to Echolens. Check that the server is running, then press Start.')
      }
      end(current)
    }
  }

  function stop() {
    session.current.stopped = true
    session.current.socket.send('stop')
    closeDevices()
    setStatus('finishing')
  }

  function readLips() {
    setReading(true)
    patch(() => ({ lips: '' }))
    const recorder = new MediaRecorder(new MediaStream(stream.getVideoTracks()))
    const parts = []
    recorder.ondataavailable = (event) => parts.push(event.data)
    recorder.onstop = async () => {
      try {
        const reply = await fetch('/lips', { method: 'POST', body: new Blob(parts) })
        const body = await reply.json()
        if (!reply.ok) throw new Error(body.detail)
        patch(() => ({ lips: body.text }))
      } catch (error) {
        note(`Lip reading: ${error.message}`)
      }
      setReading(false)
    }
    recorder.start()
    setTimeout(() => recorder.state === 'recording' && recorder.stop(), LIP_SECONDS * 1000)
  }

  return { status, stream, reading, start, stop, readLips, ...data }
}
