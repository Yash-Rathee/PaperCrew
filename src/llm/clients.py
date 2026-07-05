"""
LLM client wrapper — Hugging Face Inference API only.

Single entry point (get_completion) used by every agent. Runs against
Hugging Face's free serverless Inference API — an open-source model
(Mistral by default), hosted by HF rather than run locally, so it
works both in local development and once deployed (e.g. Streamlit
Community Cloud) without any local model server or paid API key.
"""

from src.utils.config import HF_MODEL_NAME, HF_API_TOKEN


def get_completion(prompt: str, system: str = "") -> str:
    """
    Sends a single prompt + system instruction to the Hugging Face
    Inference API and returns raw text. Agents parse that text
    (usually JSON) themselves -- this function stays format-agnostic
    on purpose.
    """
    from huggingface_hub import InferenceClient

    if not HF_API_TOKEN:
        raise RuntimeError(
            "HF_API_TOKEN is missing. Get a free token at "
            "https://huggingface.co/settings/tokens and set it in .env "
            "(local) or Streamlit secrets (deployed)."
        )

    client = InferenceClient(model=HF_MODEL_NAME, token=HF_API_TOKEN)

    response = client.chat_completion(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_tokens=1024,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()