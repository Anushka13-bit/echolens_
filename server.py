import asyncio
import logging
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pipeline import emotion, lipread, speakers, transcribe
from pipeline.live import RATE, Utterances
from pipeline.summarize import summarize

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@lru_cache
def model(name):
    """Loaded on first use, once. A failed load is retried next time."""
    return {"Transcript": transcribe, "People": speakers, "Emotion": emotion,
            "Lip reading": lipread}[name].load()


def same_site(connection):
    """Other websites open in the browser must not reach this server."""
    origin = connection.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == connection.headers.get("host")


class Session:
    def __init__(self):
        self.lines, self.languages = [], Counter()
        self.people = None
        self.notes = []
        self.failed = set()

    def attempt(self, label, step):
        """A failed step becomes one note; the rest carries on."""
        try:
            return step()
        except Exception as error:
            logging.exception(label)
            if label not in self.failed:
                self.failed.add(label)
                self.notes.append({"type": "note", "text": f"{label}: {error}"})

    def warm_up(self):
        for name in ("Transcript", "People", "Emotion"):
            self.attempt(name, lambda: model(name))

    def who(self, audio):
        self.people = self.people or speakers.People(model("People"))
        return self.people.name(audio)

    def hear(self, start, audio):
        heard = self.attempt("Transcript",
                             lambda: transcribe.transcribe(audio, model("Transcript")))
        if not heard or not heard[0]:
            return []
        text, language = heard
        line = {"type": "line", "start": start, "end": start + len(audio) / RATE, "text": text,
                "language": language,
                "speaker": self.attempt("People", lambda: self.who(audio)),
                "emotion": self.attempt("Emotion",
                                        lambda: emotion.detect(audio, model("Emotion")))}
        self.lines.append(line)
        self.languages[language] += 1
        return [line]

    def finish(self):
        if not self.lines:
            self.notes.append({"type": "note", "text": "No speech was heard."})
            return []
        text = "\n".join(f"{line['speaker'] or 'Someone'}: {line['text']}" for line in self.lines)
        language = self.languages.most_common(1)[0][0]
        summary = self.attempt("Summary", lambda: summarize(text, language))
        return [{"type": "summary", "text": summary}] if summary else []


@app.websocket("/ws")
async def live(ws: WebSocket):
    """In: 16 kHz mono 16-bit audio, then any text message to stop. Out: JSON messages."""
    if not same_site(ws):
        return await ws.close(1008)
    await ws.accept()
    session, cutter, queue = Session(), Utterances(), asyncio.Queue()

    async def send(step, *args):
        messages = await asyncio.to_thread(step, *args) or []
        notes, session.notes = session.notes, []
        for message in messages + notes:
            await ws.send_json(message)

    async def work():
        while (utterance := await queue.get()) is not None:
            await send(session.hear, *utterance)

    worker = None
    try:
        await send(session.warm_up)
        await ws.send_json({"type": "ready"})
        worker = asyncio.create_task(work())
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            if not message.get("bytes"):
                break
            samples = np.frombuffer(message["bytes"], "<i2").astype("float32") / 32768
            for utterance in await asyncio.to_thread(cutter.feed, samples):
                queue.put_nowait(utterance)
        for utterance in await asyncio.to_thread(cutter.flush):
            queue.put_nowait(utterance)
        queue.put_nowait(None)
        await worker
        await send(session.finish)
        await ws.send_json({"type": "done"})
        await ws.close()
    except WebSocketDisconnect:
        pass
    finally:
        if worker:
            worker.cancel()


@app.post("/lips")
async def lips(request: Request):
    if not same_site(request):
        raise HTTPException(403)
    with tempfile.NamedTemporaryFile() as clip:
        clip.write(await request.body())
        clip.flush()
        try:
            text = await asyncio.to_thread(
                lambda: lipread.read_lips(clip.name, model("Lip reading")))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except Exception as error:
            logging.exception("Lip reading")
            raise HTTPException(500, "Lip reading failed. Face the camera and try again.") from error
    return {"text": text}


DIST = Path(__file__).with_name("web") / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8599)
