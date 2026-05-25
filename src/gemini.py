"""
gemini.py
Tutto ciò che riguarda Gemini: client, retry, e i tre step di elaborazione.

Step 1 – trascrizione fedele nella lingua originale
Step 2 – analisi strutturata dalla trascrizione (JSON)
Step 3 – riformulazione sobria in italiano
"""

import json
import logging
import mimetypes
import re
import time
from pathlib import Path

from google import genai
from google.genai import types as genai_types

from src.models import Topic

log = logging.getLogger("audio_doc.gemini")

# ── Modelli ────────────────────────────────────────────────────────────────
_MODEL_PRIMARY  = "gemini-2.5-flash"
_MODEL_FALLBACK = "gemini-2.5-flash-lite"

# ── Formati audio ──────────────────────────────────────────────────────────
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".weba", ".webm"}
AUDIO_MIME = {
    ".mp3":  "audio/mpeg",
    ".wav":  "audio/wav",
    ".m4a":  "audio/mp4",
    ".ogg":  "audio/ogg",
    ".flac": "audio/flac",
    ".aac":  "audio/aac",
    ".opus": "audio/opus",
    ".weba": "audio/webm",
    ".webm": "audio/webm",
}

# Alto per audio lunghi; Gemini 2.5 Flash supporta fino a 65_000 token
_TRANSCRIPTION_MAX_TOKENS = 65_000

# ── Prompt costanti ──────────────────────────────────────────────────────────
_TRANSCRIPTION_PROMPT_TPL = (
    "Trascrivi fedelmente tutto il parlato di questo audio. "
    "Rispondi SOLO con il testo della trascrizione, senza prefissi, titoli o formattazione. "
    "Non aggiungere nulla che non sia stato detto nell'audio."
)

_ANALYSIS_SCHEMA = (
    "Analizza questa trascrizione audio e rispondi SOLO con JSON valido.\n"
    'topics: lista di oggetti con "title", "time_range" (es. "00:05:30 - 00:12:45" oppure "05:30 - 12:45"), "description".\n'
    '{"title":"Titolo breve e descrittivo in italiano",'
    '"summary":"Sommario del contenuto in 5-7 frasi in italiano",'
    '"topics":[{"title":"...","time_range":"HH:MM:SS - HH:MM:SS o MM:SS - MM:SS","description":"..."}],'
    '"key_points":["punto chiave 1","punto chiave 2"]}'
)

_REPHRASE_PROMPT = (
    "Prendi questa trascrizione audio grezza e riformulala in un testo italiano corretto, "
    "ben strutturato e professionale.\n"
    'Elimina le ripetizioni, le pausette ("eh", "uh", "cioè", "tipo", ecc.), '
    "i riempitivi e le parole inutili.\n"
    "Introduci formule e termini tecnici dove appropriato. Per le formule, usa $ per formule inline "
    "(es. $E=mc^2$) e $$ per formule in blocco.\n"
    "Mantieni il significato e gli argomenti originali, rendendo il testo fluido e leggibile.\n"
    "Rispondi SOLO con il testo riformulato, senza prefissi o note."
)


# ═══════════════════════════════════════════════════════════════════════════
# Client – singleton per processo
# ═══════════════════════════════════════════════════════════════════════════
_client: genai.Client | None = None


def init_client(api_key: str) -> None:
    """Inizializza il client Gemini. Da chiamare una sola volta all'avvio."""
    global _client
    _client = genai.Client(api_key=api_key)


def _get_client() -> genai.Client:
    if _client is None:
        raise RuntimeError("Client Gemini non inizializzato. Chiama init_client() prima.")
    return _client


# ═══════════════════════════════════════════════════════════════════════════
# Retry
# ═══════════════════════════════════════════════════════════════════════════
def _gemini_call(contents: list, config=None, max_retries: int = 5) -> str:
    """
    Chiama Gemini con retry automatico su 429 / 503.
    Al primo 429 passa al modello fallback; gli errori successivi aspettano
    con back-off lineare (+ eventuale retryDelay dal server).
    """
    client = _get_client()
    model  = _MODEL_PRIMARY

    for attempt in range(max_retries):
        try:
            kwargs = {"model": model, "contents": contents}
            if config:
                kwargs["config"] = config
            response = client.models.generate_content(**kwargs)
            if response.text is None:
                raise ValueError("Risposta vuota da Gemini (MALFORMED_RESPONSE)")
            return response.text.strip()

        except Exception as exc:
            err          = str(exc)
            rate_limited = "429" in err
            unavailable  = "503" in err or "UNAVAILABLE" in err

            if not (rate_limited or unavailable) or attempt == max_retries - 1:
                raise

            if rate_limited and model == _MODEL_PRIMARY:
                model = _MODEL_FALLBACK
                log.warning("  [Gemini] 429 RESOURCE_EXHAUSTED – passo a %s", _MODEL_FALLBACK)

            wait  = 30 if unavailable else 60
            match = re.search(r"retryDelay.*?(\d+)s", err)
            if match:
                wait = int(match.group(1)) + 5
            wait += attempt * 10

            label = "UNAVAILABLE" if unavailable else "Rate limit"
            log.warning("  [Gemini] %s – attendo %ds (tentativo %d/%d)…",
                        label, wait, attempt + 1, max_retries)
            for remaining in range(wait, 0, -1):
                print(f"  [Gemini] riprovo tra {remaining}s  ", end="\r", flush=True)
                time.sleep(1)
            print(" " * 40, end="\r", flush=True)


# ═══════════════════════════════════════════════════════════════════════════
# JSON parsing robusto
# ═══════════════════════════════════════════════════════════════════════════
def _sanitize_json(raw: str) -> str:
    """
    Rimuove fence markdown e normalizza i caratteri di controllo nei valori
    stringa JSON (es. newline letterali che causano "Invalid control character").
    Scansione char-by-char per tracciare se siamo dentro una stringa JSON.
    """
    raw = raw.strip().lstrip("\ufeff")

    # Rimuovi fence ```json … ```
    if raw.startswith("```"):
        parts = raw.split("```")
        raw   = parts[1].lstrip("json").strip()

    ctrl_map = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
    result, in_str, i = [], False, 0

    while i < len(raw):
        ch = raw[i]
        if in_str:
            if ch == "\\":
                result.append(ch)
                i += 1
                if i < len(raw):
                    result.append(raw[i])
            elif ch == '"':
                in_str = False
                result.append(ch)
            else:
                result.append(ctrl_map.get(ch, ch))
        else:
            if ch == '"':
                in_str = True
            result.append(ch)
        i += 1

    return "".join(result)


def _parse_json(raw: str) -> dict:
    """Parsing JSON con tre tentativi progressivi di pulizia."""
    cleaned = _sanitize_json(raw)

    # Tentativo 1 – parsing diretto
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Tentativo 2 – estrai il primo oggetto JSON valido
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    # Tentativo 3 – rimuovi tutti i caratteri di controllo residui
    sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    return json.loads(sanitized)


# ═══════════════════════════════════════════════════════════════════════════
# System prompt
# ═══════════════════════════════════════════════════════════════════════════
def _system_prompt(sources_text: str) -> str:
    """
    Il contesto delle fonti va nel system_instruction (fatturato una volta
    per sessione) invece che nel corpo di ogni richiesta.
    """
    base = "Sei un esperto trascrittore e analista di contenuti audio. Rispondi sempre in italiano."
    if not sources_text:
        return base
    return (
        f"{base}\n\n"
        "Documenti di contesto disponibili — usali per arricchire l'analisi:\n\n"
        f"{sources_text}"
    )


def _config(sources_text: str, **kwargs) -> genai_types.GenerateContentConfig:
    return genai_types.GenerateContentConfig(
        system_instruction=_system_prompt(sources_text),
        **kwargs,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Step 1 – Trascrizione
# ═══════════════════════════════════════════════════════════════════════════
def transcribe_audio(audio_path: str, sources_text: str) -> str:
    """
    Step 1: trascrive l'audio nella lingua originale.
    Gemini rileva automaticamente la lingua durante la trascrizione.
    
    Restituisce la trascrizione come testo puro.
    """
    ext        = Path(audio_path).suffix.lower()
    mime_type  = AUDIO_MIME.get(ext) or mimetypes.guess_type(audio_path)[0] or "audio/mpeg"

    with open(audio_path, "rb") as fh:
        audio_part = genai_types.Part.from_bytes(data=fh.read(), mime_type=mime_type)

    transcript = _gemini_call(
        [audio_part, _TRANSCRIPTION_PROMPT_TPL],
        _config(sources_text, max_output_tokens=_TRANSCRIPTION_MAX_TOKENS),
    )
    
    # Avviso se la trascrizione potrebbe essere troncata
    if len(transcript) > _TRANSCRIPTION_MAX_TOKENS * 4:  # Euristica: ~4 char per token
        log.warning("      [Trascrizione] Potrebbe essere troncata (~%d token)", 
                   len(transcript) // 4)
    
    return transcript


# ═══════════════════════════════════════════════════════════════════════════
# Step 2 – Analisi strutturata
# ═══════════════════════════════════════════════════════════════════════════
def analyze_transcript(transcript: str, original_lang: str, sources_text: str) -> dict:
    """
    Step 2: analisi strutturata dalla trascrizione in chiaro.
    Non richiede l'audio → costo token molto inferiore rispetto allo step 1.
    """
    prompt = (
        f"Lingua originale dell'audio: {original_lang}\n\n"
        f"TRASCRIZIONE:\n{transcript}\n\n"
        f"{_ANALYSIS_SCHEMA}"
    )
    raw  = _gemini_call([prompt], _config(sources_text))
    data = _parse_json(raw)

    topics = [
        Topic(
            title=t.get("title", ""),
            time_range=t.get("time_range", "N/D"),
            description=t.get("description", ""),
        )
        for t in data.get("topics", [])
        if isinstance(t, dict)
    ]

    return {
        "title":        data.get("title",        "Audio senza titolo"),
        "summary":      data.get("summary",      "Sommario non disponibile."),
        "topics":       topics,
        "key_points":   data.get("key_points",   []),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Step 3 – Riformulazione sobria
# ═══════════════════════════════════════════════════════════════════════════
def rephrase_transcript(transcript: str, sources_text: str) -> str:
    """
    Step 3: riformula la trascrizione grezza in italiano corretto e professionale.
    Rimuove riempitivi, ripetizioni e pausette.
    """
    prompt = f"{_REPHRASE_PROMPT}\n\nTrascrizione:\n{transcript}"
    return _gemini_call([prompt], _config(sources_text))
