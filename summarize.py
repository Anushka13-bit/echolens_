import subprocess
import re

def extract_text_from_output(response: str) -> str:
    """
    Extract plain text from Ollama output (strip markdown/code blocks if any)
    """
    code_blocks = re.findall(r"```(?:[a-zA-Z]+)?\n([\s\S]*?)```", response)
    if code_blocks:
        return code_blocks[0].strip()
    return response.strip()

def summarize_text_with_codellama(text: str) -> str:
    """
    Summarize input text using codellama:7b-instruct via subprocess.
    """
    if not text.strip():
        return "⚠ No text to summarize."

    # Construct the prompt
    prompt = f"""Please summarize the following conversation in:
- 3 concise bullet points
- 1 actionable next step

Conversation:
{text}

Output only the text, no markdown or code blocks.
"""

    try:
        # Call Ollama via subprocess
        result = subprocess.run(
            ["ollama", "run", "codellama:7b-instruct"],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=120  # seconds
        )

        response = result.stdout.strip()
        summary = extract_text_from_output(response)
        return summary

    except subprocess.TimeoutExpired:
        return "❌ Error: Model timed out."
    except Exception as e:
        return f"❌ Error: {e}"

# ------------------ Main Program ------------------
if __name__ == "__main__":
    text_to_summarize = input("Paste your text to summarize:\n")
    summary = summarize_text_with_codellama(text_to_summarize)
    print("\n🤖 AI Generated Summary:\n")
    print(summary)


    