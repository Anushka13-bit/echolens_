import { useEffect, useRef } from 'react'
import { useLive } from './useLive.js'

const clock = (seconds) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`

const language = (code) => new Intl.DisplayNames(['en'], { type: 'language' }).of(code)

const color = (speaker) => `var(--person-${((Number(speaker?.split(' ')[1]) || 1) - 1) % 6})`

const STATUS = {
  idle: '',
  starting: 'Allow the camera and microphone if asked. The first start also downloads the speech models.',
  live: 'Listening',
  finishing: 'Finishing the transcript and writing the summary. This can take a few minutes.',
  done: '',
}

function Timeline({ lines, seconds }) {
  const total = Math.max(seconds, 30)
  return (
    <div className="timeline" role="img" aria-label="Who spoke when">
      {lines.map((line) => (
        <span
          key={line.start}
          title={`${line.speaker ?? 'Someone'}, ${clock(line.start)}`}
          style={{
            left: `${(line.start / total) * 100}%`,
            width: `${((line.end - line.start) / total) * 100}%`,
            background: color(line.speaker),
          }}
        />
      ))}
    </div>
  )
}

function Camera({ stream, status, level }) {
  const video = useRef(null)
  const hasPicture = Boolean(stream?.getVideoTracks().length)
  useEffect(() => {
    if (video.current) video.current.srcObject = stream
  }, [stream, hasPicture])
  return (
    <div className="camera">
      {hasPicture
        ? <video ref={video} autoPlay muted playsInline />
        : <p>{stream ? 'No camera. Listening only.' : 'Your camera appears here.'}</p>}
      {status === 'live' && (
        <meter className="level" aria-label="Microphone level" value={level} />
      )}
    </div>
  )
}

function People({ lines }) {
  const talk = {}
  for (const line of lines) {
    if (line.speaker) talk[line.speaker] = (talk[line.speaker] ?? 0) + line.end - line.start
  }
  const total = Object.values(talk).reduce((sum, time) => sum + time, 0)
  if (!total) return null
  return (
    <section>
      <h2>People</h2>
      <ul className="people">
        {Object.entries(talk).map(([name, time]) => (
          <li key={name} style={{ '--person': color(name) }}>
            <span className="name">{name}</span>
            <span>{Math.round((time / total) * 100)}% of the talking</span>
          </li>
        ))}
      </ul>
    </section>
  )
}

function Transcript({ lines, status }) {
  const list = useRef(null)
  const atEnd = useRef(true)
  useEffect(() => {
    if (atEnd.current) list.current?.scrollTo({ top: list.current.scrollHeight })
  }, [lines])
  if (!lines.length) {
    return (
      <p className="empty">
        {status === 'live'
          ? 'Start talking. Each sentence appears after a short pause.'
          : 'Press Start and talk. You will see who said what, and how they sounded.'}
      </p>
    )
  }
  return (
    <ol
      className="lines"
      ref={list}
      tabIndex={0}
      aria-live="polite"
      onScroll={({ currentTarget: el }) => {
        atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40
      }}
    >
      {lines.map((line) => (
        <li key={line.start} style={{ '--person': color(line.speaker) }}>
          <div className="who">
            <span className="name">{line.speaker ?? 'Someone'}</span>
            {line.emotion && <span>{line.emotion}</span>}
            <time>{clock(line.start)}</time>
          </div>
          <p lang={line.language}>{line.text}</p>
        </li>
      ))}
    </ol>
  )
}

export default function App() {
  const live = useLive()
  const { status, stream, lines, notes, summary, lips, seconds } = live
  const languages = [...new Set(lines.map((line) => language(line.language)))]
  const running = status === 'live'

  return (
    <>
      <header>
        <h1><img src="/icon.svg" alt="" />Echolens</h1>
        <p className="status" role="status">{STATUS[status]}</p>
        {(running || seconds > 0) && <span className="clock">{clock(seconds)}</span>}
        {running
          ? <button className="stop" onClick={live.stop}>Stop</button>
          : (
            <button onClick={live.start} disabled={status === 'starting' || status === 'finishing'}>
              {status === 'done' ? 'Start again' : 'Start'}
            </button>
          )}
      </header>

      {seconds > 0 && <Timeline lines={lines} seconds={seconds} />}

      <main>
        <div className="side">
          <Camera stream={stream} status={status} level={live.level} />
          {running && stream?.getVideoTracks().length > 0 && (
            <button className="quiet" onClick={live.readLips} disabled={live.reading}>
              {live.reading ? 'Reading lips. Keep facing the camera.' : 'Read lips for 8 seconds'}
            </button>
          )}
          {lips && <section><h2>Lip-read text</h2><p>{lips}</p></section>}
          <People lines={lines} />
          {notes.length > 0 && (
            <ul className="notes" role="alert">
              {notes.map((text, i) => <li key={i}>{text}</li>)}
            </ul>
          )}
        </div>

        <div className="talk">
          {summary && <section className="summary"><h2>Summary</h2><p>{summary}</p></section>}
          <section className="transcript">
            <h2>Transcript {languages.length > 0 && <small>{languages.join(', ')}</small>}</h2>
            <Transcript lines={lines} status={status} />
          </section>
        </div>
      </main>
    </>
  )
}
