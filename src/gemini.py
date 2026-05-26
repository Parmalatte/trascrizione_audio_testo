"""
gemini.py
Tutto ciò che riguarda Gemini: client, retry, e i tre step di elaborazione.

Step 1 – trascrizione fedele nella lingua originale
         (con splitting automatico per file lunghi via pydub)
Step 2 – analisi strutturata dalla trascrizione (JSON)
Step 3 – riformulazione sobria in italiano
"""

import json
import logging
import mimetypes
import re
import tempfile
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

# ── Parametri trascrizione ─────────────────────────────────────────────────

# Soglia in minuti oltre la quale si attiva lo splitting automatico.
# Abbassata a 8 min: lezioni con molto parlato ripetitivo causano loop
# di allucinazione già a 15 minuti.
_SPLIT_THRESHOLD_MINUTES = 8

# Durata di ogni chunk in minuti.
# 8 minuti ≈ 1-2k token di output per parlato tecnico: abbondantemente
# dentro i limiti e sufficiente a prevenire i loop.
_CHUNK_DURATION_MINUTES = 8

# Limite token per singolo chunk: 8 min ≈ ~5000 token (~20k caratteri)
# Molto più basso di MAX_TOKENS per prevenire allucinazioni.
_CHUNK_MAX_TOKENS = 8_000

# Overlap tra chunk in secondi.
_CHUNK_OVERLAP_SECONDS = 15


# ── Prompt costanti ────────────────────────────────────────────────────────
_TRANSCRIPTION_PROMPT_TPL = (
    "Trascrivi fedelmente e integralmente tutto il parlato presente in questo audio, "
    "nella lingua in cui viene pronunciato (non tradurre).\n"
    "Segui l'audio in ordine cronologico dall'inizio alla fine.\n"
    "Non ripetere mai sezioni già trascritte.\n"
    "Se una parte dell'audio non è comprensibile, scrivi [incomprensibile].\n"
    "Rispondi SOLO con il testo della trascrizione, senza titoli, prefissi o formattazione."
)

# Versione del prompt per chunk intermedi: include il contesto della fine
# del chunk precedente per aiutare il modello a non ripetere e a raccordare.
_TRANSCRIPTION_CHUNK_PROMPT_TPL = (
    "Trascrivi fedelmente e integralmente tutto il parlato presente in questo segmento audio, "
    "nella lingua in cui viene pronunciato (non tradurre).\n"
    "Segui l'audio in ordine cronologico dall'inizio alla fine del segmento.\n"
    "Non ripetere mai sezioni già trascritte.\n"
    "Se una parte non è comprensibile, scrivi [incomprensibile].\n\n"
    "CONTESTO — Fine del segmento precedente (NON riscrivere questo, è già stato trascritto):\n"
    "«{prev_tail}»\n\n"
    "Rispondi SOLO con la trascrizione del segmento corrente, senza titoli o prefissi."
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
    raw = raw.strip().lstrip("\ufeff")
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
    cleaned = _sanitize_json(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    return json.loads(sanitized)


# ═══════════════════════════════════════════════════════════════════════════
# System prompt
# ═══════════════════════════════════════════════════════════════════════════
def _system_prompt(sources_text: str, task: str = "analysis") -> str:
    if task == "transcription":
        # Nessun riferimento all'italiano: il modello deve trascrivere
        # nella lingua originale senza pressioni a tradurre.
        # Le fonti non vengono incluse per non distrarre.
        return (
            "Sei un trascrittore professionale di audio. "
            "Il tuo unico compito è produrre una trascrizione fedele e completa "
            "nella lingua originale dell'audio, senza tradurre e senza aggiungere nulla."
        )

    base = "Sei un esperto trascrittore e analista di contenuti audio. Rispondi sempre in italiano."
    if not sources_text:
        return base
    return (
        f"{base}\n\n"
        "Documenti di contesto disponibili — usali per arricchire l'analisi:\n\n"
        f"{sources_text}"
    )


def _config(sources_text: str, task: str = "analysis", **kwargs) -> genai_types.GenerateContentConfig:
    return genai_types.GenerateContentConfig(
        system_instruction=_system_prompt(sources_text, task=task),
        **kwargs,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Splitting audio con pydub
# ═══════════════════════════════════════════════════════════════════════════
def _get_audio_duration_minutes(audio_path: str) -> float:
    """Restituisce la durata in minuti del file audio. Richiede pydub."""
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(audio_path)
        return len(audio) / 1000 / 60  # ms → minuti
    except Exception as exc:
        log.warning("    [Split] Impossibile leggere la durata: %s", exc)
        return 0.0


def _split_audio(audio_path: str, chunk_minutes: int, overlap_seconds: int) -> list[tuple[Path, int]]:
    """
    Divide l'audio in chunk di `chunk_minutes` minuti con overlap di
    `overlap_seconds` secondi tra chunk consecutivi.

    Restituisce una lista di (path_chunk_temporaneo, offset_secondi).
    I file temporanei sono in formato mp3 per minimizzare le dimensioni.
    I file devono essere cancellati dal chiamante dopo l'uso.
    """
    from pydub import AudioSegment

    audio      = AudioSegment.from_file(audio_path)
    total_ms   = len(audio)
    chunk_ms   = chunk_minutes * 60 * 1000
    overlap_ms = overlap_seconds * 1000

    chunks: list[tuple[Path, int]] = []
    start_ms = 0
    chunk_idx = 0

    while start_ms < total_ms:
        end_ms  = min(start_ms + chunk_ms, total_ms)
        segment = audio[start_ms:end_ms]

        tmp = tempfile.NamedTemporaryFile(
            suffix=".mp3", delete=False,
            prefix=f"chunk_{chunk_idx:03d}_"
        )
        segment.export(tmp.name, format="mp3", bitrate="64k")
        tmp.close()

        offset_sec = start_ms // 1000
        chunks.append((Path(tmp.name), offset_sec))

        log.info(
            "    [Split] Chunk %d: %s – %s (%d s)",
            chunk_idx + 1,
            _fmt_time(start_ms // 1000),
            _fmt_time(end_ms // 1000),
            (end_ms - start_ms) // 1000,
        )

        chunk_idx += 1
        # Il prossimo chunk inizia chunk_ms dopo l'inizio attuale,
        # ma con un passo indietro di overlap per raccordare le frasi.
        start_ms += chunk_ms - overlap_ms

    return chunks


def _fmt_time(seconds: int) -> str:
    """Formatta secondi in HH:MM:SS."""
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ═══════════════════════════════════════════════════════════════════════════
# Trascrizione di un singolo chunk audio
# ═══════════════════════════════════════════════════════════════════════════
def _transcribe_chunk(chunk_path: Path, prev_tail: str) -> str:
    """
    Trascrive un singolo chunk audio.
    Se `prev_tail` non è vuoto, lo include nel prompt come contesto
    per evitare ripetizioni a cavallo tra chunk.
    """
    with open(chunk_path, "rb") as fh:
        audio_part = genai_types.Part.from_bytes(data=fh.read(), mime_type="audio/mpeg")

    if prev_tail:
        prompt = _TRANSCRIPTION_CHUNK_PROMPT_TPL.format(prev_tail=prev_tail[-300:])
    else:
        prompt = _TRANSCRIPTION_PROMPT_TPL

    return _gemini_call(
        [audio_part, prompt],
        _config("", task="transcription", max_output_tokens=_CHUNK_MAX_TOKENS),
    )


def _stitch_chunks(parts: list[str], overlap_seconds: int) -> str:
    """
    Unisce i chunk di testo rimuovendo la sovrapposizione tra chunk consecutivi.

    L'overlap in secondi corrisponde a ~overlap_seconds * 3 parole parlate
    (stima conservativa per parlato lento/tecnico). Usiamo questa euristica
    per tagliare le parole duplicate a cavallo tra chunk, cercando un punto
    di raccordo comune tra la coda del chunk precedente e l'inizio del successivo.
    """
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]

    result = parts[0]

    for current in parts[1:]:
        # Cerca le ultime N parole della coda del testo accumulato
        # nelle prime M parole dell'inizio del chunk corrente.
        tail_words    = result.split()[-60:]   # ultime ~60 parole dell'accumulato
        current_words = current.split()[:120]  # prime ~120 parole del chunk corrente

        overlap_start = _find_overlap(tail_words, current_words)

        if overlap_start is not None:
            # Taglia le parole duplicate dall'inizio del chunk corrente
            current_trimmed = " ".join(current.split()[overlap_start:])
            result = result + "\n" + current_trimmed
        else:
            # Nessun overlap rilevato: unisci direttamente
            result = result + "\n" + current

    return result.strip()


def _find_overlap(tail_words: list[str], head_words: list[str], min_match: int = 5) -> int | None:
    """
    Cerca la sequenza più lunga di parole in comune tra la fine di `tail_words`
    e l'inizio di `head_words`.

    Restituisce l'indice in `head_words` da cui inizia il testo NON sovrapposto,
    oppure None se non trova corrispondenza sufficiente.
    """
    tail_str = " ".join(tail_words).lower()

    # Prova sequenze di lunghezza decrescente (da 15 a min_match parole)
    for seq_len in range(min(15, len(head_words)), min_match - 1, -1):
        candidate = " ".join(head_words[:seq_len]).lower()
        if candidate in tail_str:
            return seq_len  # tutto ciò che precede l'indice seq_len è già nell'accumulato

    return None


# ═══════════════════════════════════════════════════════════════════════════
# Step 1 – Trascrizione (con splitting automatico)
# ═══════════════════════════════════════════════════════════════════════════
def transcribe_audio(audio_path: str, sources_text: str) -> str:
    """
    Step 1: trascrive l'audio nella lingua originale.

    - Se l'audio è <= _SPLIT_THRESHOLD_MINUTES: singola chiamata Gemini.
    - Se l'audio è >  _SPLIT_THRESHOLD_MINUTES: split in chunk da
      _CHUNK_DURATION_MINUTES con overlap di _CHUNK_OVERLAP_SECONDS,
      trascrizione separata per ogni chunk, poi unione intelligente.
    """
    duration = _get_audio_duration_minutes(audio_path)
    filename = Path(audio_path).name

    if duration > 0:
        log.info("    [Step 1] Durata rilevata: %.1f min", duration)

    if duration <= _SPLIT_THRESHOLD_MINUTES:
        # ── Percorso veloce: file corto, singola chiamata ──────────────────
        return _transcribe_single(audio_path)
    else:
        # ── Percorso splitting: file lungo ─────────────────────────────────
        log.info(
            "    [Step 1] Audio lungo (%.1f min > %d min) — attivo splitting in chunk da %d min",
            duration, _SPLIT_THRESHOLD_MINUTES, _CHUNK_DURATION_MINUTES,
        )
        return _transcribe_chunked(audio_path)


def _transcribe_single(audio_path: str) -> str:
    """Trascrizione senza splitting (file <= soglia)."""
    ext       = Path(audio_path).suffix.lower()
    mime_type = AUDIO_MIME.get(ext) or mimetypes.guess_type(audio_path)[0] or "audio/mpeg"

    with open(audio_path, "rb") as fh:
        audio_part = genai_types.Part.from_bytes(data=fh.read(), mime_type=mime_type)

    transcript = _gemini_call(
        [audio_part, _TRANSCRIPTION_PROMPT_TPL],
        _config("", task="transcription", max_output_tokens=_CHUNK_MAX_TOKENS),
    )

    if _has_repetition_loop(transcript):
        log.warning(
            "    [Step 1] ⚠️  Loop rilevato in '%s' — considera di abbassare "
            "_SPLIT_THRESHOLD_MINUTES (attuale: %d min)",
            Path(audio_path).name, _SPLIT_THRESHOLD_MINUTES,
        )

    log.info("    [Step 1] OK — %d caratteri", len(transcript))
    return transcript


def _transcribe_chunked(audio_path: str) -> str:
    """Trascrizione con splitting automatico per file lunghi."""
    chunks = _split_audio(audio_path, _CHUNK_DURATION_MINUTES, _CHUNK_OVERLAP_SECONDS)
    total  = len(chunks)
    parts: list[str] = []
    prev_tail = ""

    try:
        for idx, (chunk_path, offset_sec) in enumerate(chunks, start=1):
            log.info(
                "    [Step 1] Trascrivo chunk %d/%d (offset %s)…",
                idx, total, _fmt_time(offset_sec),
            )
            try:
                chunk_text = _transcribe_chunk(chunk_path, prev_tail)
                parts.append(chunk_text)
                # Salva la coda per il contesto del prossimo chunk
                prev_tail = chunk_text
                log.info(
                    "    [Step 1] Chunk %d/%d OK — %d caratteri",
                    idx, total, len(chunk_text),
                )
            except Exception as exc:
                log.error("    [Step 1] Errore chunk %d/%d: %s", idx, total, exc)
                parts.append(f"[ERRORE TRASCRIZIONE CHUNK {idx}]")
    finally:
        # Cancella sempre i file temporanei, anche in caso di eccezione
        for chunk_path, _ in chunks:
            try:
                chunk_path.unlink(missing_ok=True)
            except Exception:
                pass

    transcript = _stitch_chunks(parts, _CHUNK_OVERLAP_SECONDS)
    log.info("    [Step 1] OK — %d chunk → %d caratteri totali", total, len(transcript))
    return transcript


def _has_repetition_loop(text: str, block_size: int = 200, threshold: int = 3) -> bool:
    """Rileva loop di allucinazione nella seconda metà della trascrizione."""
    if len(text) < block_size * (threshold + 1):
        return False
    tail   = text[len(text) // 2:]
    sample = tail[:block_size]
    return tail.count(sample) > threshold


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
    raw  = _gemini_call([prompt], _config(sources_text, task="analysis"))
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
        "title":        data.get("title",      "Audio senza titolo"),
        "summary":      data.get("summary",    "Sommario non disponibile."),
        "topics":       topics,
        "key_points":   data.get("key_points", []),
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
    return _gemini_call([prompt], _config(sources_text, task="analysis"))


# ═══════════════════════════════════════════════════════════════════════════
# Post-processing – Deduplicazione
# ═══════════════════════════════════════════════════════════════════════════
def deduplicate_transcript(transcript: str) -> str:
    """
    Rimuove paragrafi esattamente duplicati dalla trascrizione grezza,
    mantenendo il primo occorrenza e scartando i successivi.
    Preserva l'ordine e i newline.
    """
    if not transcript:
        return transcript

    lines = transcript.split("\n")
    seen_paragraphs = set()
    result = []
    current_para = []

    for line in lines:
        # Se la riga è vuota, siamo al confine di un paragrafo
        if not line.strip():
            if current_para:
                para_text = "\n".join(current_para).strip()
                if para_text and para_text not in seen_paragraphs:
                    seen_paragraphs.add(para_text)
                    result.extend(current_para)
                    result.append("")  # Mantieni la riga vuota
                current_para = []
            else:
                # Paragrafo già vuoto, evita doppi newline
                if result and result[-1] != "":
                    result.append("")
        else:
            current_para.append(line)

    # Elabora l'ultimo paragrafo se non vuoto
    if current_para:
        para_text = "\n".join(current_para).strip()
        if para_text and para_text not in seen_paragraphs:
            seen_paragraphs.add(para_text)
            result.extend(current_para)

    return "\n".join(result).strip()