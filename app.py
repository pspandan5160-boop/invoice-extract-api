"""
Fixed Schema Invoice Extraction API
--------------------------------------
POST /extract
Body: {"invoice_text": "..."}
Response: {invoice_no, date, vendor, amount, tax, currency} - all 6 keys always present, null if missing

Environment variable required: AIPIPE_TOKEN
"""

import os
import json
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

AIPIPE_TOKEN = os.environ.get("AIPIPE_TOKEN")
CHAT_URL = "https://aipipe.org/openai/v1/chat/completions"
MODEL = "gpt-4o-mini"

REQUIRED_KEYS = ["invoice_no", "date", "vendor", "amount", "tax", "currency"]

SYSTEM_PROMPT = """You extract structured data from raw invoice text.
Return ONLY a JSON object with exactly these 6 keys, nothing else - no markdown, no explanation:
{
  "invoice_no": string or null,
  "date": string in ISO format YYYY-MM-DD or null,
  "vendor": string or null,
  "amount": number (subtotal BEFORE tax) or null,
  "tax": number (tax amount only) or null,
  "currency": string e.g. INR, USD or null
}
If a field cannot be found in the text, use null for that field. Convert any date format you see into YYYY-MM-DD.
"amount" is always the subtotal before tax is added, never the grand total."""


class ExtractRequest(BaseModel):
    invoice_text: str


@app.get("/")
async def root():
    return {"status": "ok"}


@app.post("/extract")
async def extract(req: ExtractRequest):
    if not AIPIPE_TOKEN:
        raise HTTPException(status_code=500, detail="AIPIPE_TOKEN not set on server")

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": req.invoice_text},
        ],
        "response_format": {"type": "json_object"},  # forces valid JSON output
    }
    headers = {
        "Authorization": f"Bearer {AIPIPE_TOKEN}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(CHAT_URL, headers=headers, json=payload)

    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"LLM API error: {resp.status_code} {resp.text}")

    content = resp.json()["choices"][0]["message"]["content"]

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="Model did not return valid JSON")

    # Ensure all 6 keys are always present, defaulting to null if the model dropped one
    final = {key: result.get(key) for key in REQUIRED_KEYS}
    return final
