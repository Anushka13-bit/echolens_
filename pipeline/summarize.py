import json
import urllib.error
import urllib.request

URL = "http://localhost:11434/api/generate"
MODEL = "mistral:latest"


def summarize(text: str, language: str = "en") -> str:
    if not text.strip():
        raise RuntimeError("No text to summarize.")
    prompt = f"""Please summarize the following conversation in:
- 3 concise bullet points
- 1 actionable next step

Write the summary in the language with code '{language}'.

Conversation:
{text}
"""
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())["response"].strip()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Ollama error {error.code}. Run: ollama pull {MODEL}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError("Ollama is not responding. Start it and try again.") from error
