import os
import json
import time
import random
from typing import Optional, List, Dict, Any, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
API_KEY = os.getenv("GEMINI_API_KEY")

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Güvenli defaults
DEFAULT_TIMEOUT = 30
MAX_RETRIES = 3
MAX_BACKOFF_SECONDS = 20


class GeminiError(Exception):
    """Gemini API hatalarını tek tip yakalamak için."""


def _build_url(model: str) -> str:
    return BASE_URL.format(model=model)


def _safe_get_retry_delay_seconds(resp_json: Dict[str, Any]) -> Optional[int]:
    """
    Google bazen details içinde RetryInfo.retryDelay: "31s" döndürüyor.
    """
    try:
        details = resp_json.get("error", {}).get("details", [])
        for d in details:
            if d.get("@type", "").endswith("RetryInfo"):
                delay = d.get("retryDelay", "")
                if isinstance(delay, str) and delay.endswith("s"):
                    return int(delay[:-1])
    except Exception:
        pass
    return None


def _extract_text(result: Dict[str, Any]) -> str:
    """
    Gemini response yapısı değişse bile en mantıklı text'i bulmaya çalışır.
    """
    # En yaygın:
    # result["candidates"][0]["content"]["parts"][0]["text"]
    try:
        candidates = result.get("candidates", [])
        if not candidates:
            return "Boş yanıt geldi (candidates yok)."
        content = candidates[0].get("content", {})
        parts = content.get("parts", [])
        if not parts:
            # Bazen direkt "output" benzeri alanlar olabilir
            return json.dumps(result, ensure_ascii=False)[:4000]
        # parts içinde ilk text
        for p in parts:
            if isinstance(p, dict) and "text" in p:
                return p["text"]
        return json.dumps(parts, ensure_ascii=False)[:4000]
    except Exception:
        return "Yanıt parse edilemedi."


def get_gemini_response(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    system_instruction: Optional[str] = None,
    history: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.4,
    max_output_tokens: int = 512,
) -> str:
    """
    Basit/sağlam Gemini çağrısı.
    - history: [{"role":"user"/"model","parts":[{"text":"..."}]}] formatında.
    - system_instruction: varsa modele davranış kuralı.
    """
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY .env içinde tanımlı değil.")

    url = _build_url(model)

    headers = {
        "Content-Type": "application/json",
        # Sen header ile göndermişsin; bu da çalışır:
        "X-Goog-Api-Key": API_KEY,
    }

    contents: List[Dict[str, Any]] = []
    if history:
        contents.extend(history)

    contents.append(
        {
            "role": "user",
            "parts": [{"text": prompt}],
        }
    )

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }

    if system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": system_instruction}]
        }

    last_error_text = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=DEFAULT_TIMEOUT)
        except requests.exceptions.Timeout:
            last_error_text = "Timeout: Gemini API zaman aşımına uğradı."
        except requests.exceptions.ConnectionError:
            last_error_text = "Bağlantı hatası: İnternet/DNS/Proxy kontrol et."
        except requests.exceptions.RequestException as e:
            last_error_text = f"HTTP isteği başarısız: {e}"
        else:
            # HTTP geldi
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    return _extract_text(data)
                except Exception as e:
                    raise GeminiError(f"Yanıt JSON parse edilemedi: {e}")

            # 429 -> retry
            if resp.status_code == 429:
                try:
                    data = resp.json()
                except Exception:
                    data = {}

                retry_delay = _safe_get_retry_delay_seconds(data)
                if retry_delay is None:
                    # Exponential backoff + jitter
                    backoff = min(MAX_BACKOFF_SECONDS, (2 ** attempt)) + random.random()
                else:
                    backoff = min(MAX_BACKOFF_SECONDS, retry_delay)

                last_error_text = (
                    f"429 Quota/Rate limit: {data.get('error', {}).get('message', resp.text)[:300]}"
                )
                if attempt < MAX_RETRIES:
                    time.sleep(backoff)
                    continue

            # Auth/Billing
            if resp.status_code in (401, 403):
                # Bu en sık billing + permissions
                msg = resp.text
                try:
                    data = resp.json()
                    msg = data.get("error", {}).get("message", resp.text)
                except Exception:
                    pass
                raise GeminiError(
                    f"Yetki/Billing hatası ({resp.status_code}). "
                    f"Muhtemelen faturalandırma kapalı veya API key yetkisiz.\nDetay: {msg}"
                )

            # Diğer hatalar
            last_error_text = f"API hatası {resp.status_code}: {resp.text[:500]}"

        if attempt < MAX_RETRIES:
            # Genel backoff
            backoff = min(MAX_BACKOFF_SECONDS, (2 ** attempt)) + random.random()
            time.sleep(backoff)

    # Buraya geldiyse bütün denemeler bitti
    raise GeminiError(last_error_text or "Bilinmeyen hata.")


if __name__ == "__main__":
    q = input("Kullanıcı sorusu: ").strip()
    try:
        ans = get_gemini_response(q)
        print("Yanıt:", ans)
    except Exception as e:
        print("Hata:", e)