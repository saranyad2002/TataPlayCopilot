"""
LLM client with retry logic for mock and live modes.
"""

import os
import time
from urllib import response
import requests
import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[2])
)
import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Call the LLM with retry handling.

    Parameters
    ----------
    messages : list
        Chat messages.
    temperature : float
        Sampling temperature.
    max_tokens : int
        Maximum tokens to generate.

    Returns
    -------
    str
        Model response text.
    """
    headers = {
        "Authorization": f"Bearer {os.getenv('API_KEY', 'test-key')}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    for retry in range(4):

        if os.getenv("LLM_MODE", "mock") == "live":

            response = requests.post(
                os.getenv("LLM_URL"),
                headers=headers,
                json=payload
            )

        else:

            response = mock_llm.post(
                mock_llm.URL,
                headers=headers,
                json=payload
            )
        if response.status_code == 200:
            break

        if response.status_code == 429:

            if retry == 3:
                raise RuntimeError(
                    "Rate limit exceeded after retries"
                )

            time.sleep(
                BASE_DELAY * (2 ** retry)
            )

            continue

        if response.status_code == 400:
            raise ValueError("Bad request (400)")

        if response.status_code == 401:
            raise PermissionError("Unauthorized (401)")

        if response.status_code == 404:
            raise FileNotFoundError("Not found (404)")

        raise RuntimeError(
            f"Unexpected status code: {response.status_code}"
        )
    data = response.json()

    finish_reason = data["choices"][0]["finish_reason"]

    if finish_reason == "length":
        print("Warning: finish_reason='length'")

    return data["choices"][0]["message"]["content"]
    