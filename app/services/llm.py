from __future__ import annotations

import logging
import time

import requests

logger = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "phi3:mini"
OLLAMA_CONNECT_TIMEOUT_SECONDS = 10
OLLAMA_READ_TIMEOUT_SECONDS = 600


def generate_answer(context: str, question: str, mode: str = "fast", model: str = DEFAULT_OLLAMA_MODEL) -> str:
    fast_mode = mode == "fast"
    prompt = (
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        "Answer in concise bullet points:"
    )

    payload = {
        "model": model or DEFAULT_OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "15m",
        "options": {
            # Token cap is the main latency control for local CPU inference.
            "num_predict": 96 if fast_mode else 192,
            "temperature": 0.1 if fast_mode else 0.3,
        },
    }

    start = time.perf_counter()
    try:
        response = _call_ollama(payload=payload, read_timeout=OLLAMA_READ_TIMEOUT_SECONDS)
    except requests.Timeout as exc:
        logger.warning("Ollama timed out once, retrying with extended timeout.")
        try:
            response = _call_ollama(payload=payload, read_timeout=OLLAMA_READ_TIMEOUT_SECONDS + 300)
        except requests.Timeout as retry_exc:
            raise RuntimeError(
                "Ollama timed out while generating. Your machine/model is taking too long "
                "for this request. Try a shorter question/context or warm up Ollama first."
            ) from retry_exc
    except requests.RequestException as exc:
        raise RuntimeError("Ollama is not reachable. Ensure Ollama is running.") from exc
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("LLM response time=%.2f ms", elapsed_ms)

    data = response.json()
    answer = (data.get("response") or "").strip()
    if not answer:
        raise RuntimeError("Received empty response from Ollama.")
    return answer


def _call_ollama(payload: dict, read_timeout: int) -> requests.Response:
    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=(OLLAMA_CONNECT_TIMEOUT_SECONDS, read_timeout),
    )
    response.raise_for_status()
    return response


def ollama_health_check() -> bool:
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        return response.ok
    except requests.RequestException:
        return False
