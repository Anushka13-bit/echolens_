import json
import urllib.error
import urllib.request

URL = "http://localhost:11434/api/generate"
MODEL = "mistral:latest"
CONTEXT = 16384  # tokens; Ollama silently drops the start of anything longer
# shortcut: assumes 3 bytes per token, summarize in parts if longer recordings matter
MAX_BYTES = 45_000


def summarize(text: str, language: str = "en") -> str:
    if not text.strip():
        raise RuntimeError("No text to summarize.")
    if len(text.encode()) > MAX_BYTES:
        raise RuntimeError("The transcript is too long to summarize.")
    prompt = f"""Please summarize the following conversation in:
- 3 concise bullet points
- 1 actionable next step

Write the summary in the language with code '{language}'.

Conversation:
{text}
"""
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False,
                       "options": {"num_ctx": CONTEXT}}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=1200) as response:
            return json.loads(response.read())["response"].strip()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Ollama error {error.code}. Run: ollama pull {MODEL}") from error
    except TimeoutError as error:
        raise RuntimeError("The summary took too long. Close other apps and try again.") from error
    except urllib.error.URLError as error:
        raise RuntimeError("Ollama is not responding. Start it and try again.") from error
