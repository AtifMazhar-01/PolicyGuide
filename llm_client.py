"""Gemini Developer API. Keys are sent only in request headers."""

import json
import re
import requests


class GeminiError(Exception):
    pass


class Gemini:
    def __init__(self, api_key, model):
        self.key = api_key
        if not re.fullmatch(r"gemini-[a-zA-Z0-9._-]+", model):
            raise GeminiError("Check the Gemini model ID.")
        self.model = model

    def ask(self, instruction, data):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": instruction}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(data)}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        try:
            r = requests.post(
                url, headers={"x-goog-api-key": self.key}, json=payload, timeout=(8, 65)
            )
            if r.status_code != 200:
                hint = {
                    400: "Check key, model and request settings.",
                    403: "Check access and key restrictions.",
                    404: "Select an available Gemini model.",
                    429: "Quota or rate limit reached.",
                }
                raise GeminiError(
                    f"Gemini HTTP {r.status_code}. "
                    + hint.get(r.status_code, "Try again later.")
                )
            parts = r.json()["candidates"][0]["content"]["parts"]
            return json.loads(
                "".join(p.get("text", "") for p in parts if not p.get("thought"))
            )
        except requests.RequestException:
            raise GeminiError(
                "Gemini connection failed. Check internet access."
            ) from None
        except (ValueError, TypeError, IndexError, KeyError, AttributeError):
            raise GeminiError(
                "Gemini returned an unreadable or blocked response."
            ) from None
