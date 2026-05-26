"""
pipeline.py
Orchestrazione della pipeline:
  1. Carica fonti
  2. Raccogli sezioni audio
  3. Per ogni audio: trascrivi → analizza → riformula → salva .md
  4. Salva JSON intermedio
  5. Genera file aggregato (final.md)

La pipeline usa un ThreadPoolExecutor esplicito per eseguire le chiamate
Gemini (sincrone/bloccanti) in thread separati senza bloccare l'event loop.
"""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import src.gemini as gm
from src.collectors import collect_sections
from src.models import AudioInfo, Section, Topic
from src.renderers import render_audio_md, render_refined_md
from src.sources import load_sources

log = logging.getLogger("audio_doc.pipeline")

# Numero di worker per le chiamate Gemini parallele.
# Gemini impone rate limit per minuto; tenere basso per non saturarli.
_GEMINI_WORKERS = 2


async def run(
    audio_source:   str,
    sources_dir:    str,
    doc_title:      str,
    output_dir:     str,
    output_json:    str,
    gemini_api_key: str,
) -> None:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    gm.init_client(gemini_api_key)

    log.info("\n[Pipeline] Caricamento fonti…")
    sources_text = load_sources(sources_dir)

    log.info("\n[Pipeline] Scansione audio in '%s'…", audio_source)
    sections = collect_sections(audio_source)

    if not sections:
        log.error("Nessun file audio trovato in '%s'.", audio_source)
        log.error("Formati supportati: %s", ", ".join(sorted(gm.AUDIO_EXTS)))
        return

    total = sum(len(s.audios) for s in sections)
    log.info("Trovati %d file audio in %d sezione/i\n", total, len(sections))

    loop  = asyncio.get_running_loop()
    count = 0

    with ThreadPoolExecutor(max_workers=_GEMINI_WORKERS) as pool:
        for section in sections:
            log.info("\n%s", "═" * 60)
            log.info("[Sezione] %s (%d file)", section.name, len(section.audios))

            sec_out_dir = out_root if section.name == "Generale" else out_root / section.name
            sec_out_dir.mkdir(parents=True, exist_ok=True)

            for audio in section.audios:
                count += 1
                log.info("\n  [%d/%d] %s", count, total, audio.filename)
                await _process_audio(audio, sec_out_dir, sources_text, loop, pool)

    generated_at = datetime.now().strftime("%d/%m/%Y %H:%M")

    _save_json(sections, doc_title, output_json)
    _save_refined(sections, doc_title, generated_at, out_root)
    
    print(f"\n✅ Elaborazione completata.")
    print(f"📁 Output:                {out_root}/")
    print(f"📄 Trascrizioni formali:  {out_root / 'final.md'}")
    print(f"📊 JSON intermedio:       {output_json}")
    print(f"🎵 Audio processati:      {total}")


# ═══════════════════════════════════════════════════════════════════════════
# Elaborazione singolo audio
# ═══════════════════════════════════════════════════════════════════════════

async def _process_audio(
    audio:       AudioInfo,
    out_dir:     Path,
    sources_text: str,
    loop:        asyncio.AbstractEventLoop,
    pool:        ThreadPoolExecutor,
) -> None:
    md_path   = out_dir / (Path(audio.filename).stem + ".md")
    is_cached = md_path.exists()

    if is_cached:
        _load_from_cache(audio, md_path)

    needs_transcript = not audio.transcript
    needs_refined    = not audio.transcript_refined

    # Step 1 – trascrizione (solo se non già in cache)
    if needs_transcript:
        try:
            log.info("    [Step 1] Trascrizione…")
            audio.transcript = await loop.run_in_executor(
                pool, gm.transcribe_audio, audio.audio_path, sources_text
            )
            log.info("    [Step 1] OK — %d caratteri", len(audio.transcript))
            # Post-processing: deduplicazione
            log.info("    [Step 1] Deduplicazione paragrafi…")
            audio.transcript = gm.deduplicate_transcript(audio.transcript)
            log.info("    [Step 1] Deduplicazione OK — %d caratteri", len(audio.transcript))
        except Exception as exc:
            log.error("    [Step 1] Errore: %s", exc)
            audio.transcript = ""

    # Step 2 – analisi strutturata (solo al primo run, non da cache)
    if audio.transcript and not is_cached:
        try:
            log.info("    [Step 2] Analisi strutturata…")
            meta = await loop.run_in_executor(
                pool, gm.analyze_transcript,
                audio.transcript, "N/D", sources_text
            )
            _apply_meta(audio, meta)
            log.info("    [Step 2] '%s' [%s] — %d punti, %d argomenti",
                     audio.title, audio.content_type,
                     len(audio.key_points), len(audio.topics))
        except Exception as exc:
            log.error("    [Step 2] Errore analisi: %s", exc)
            _apply_fallback_meta(audio)
    elif not audio.transcript:
        _apply_fallback_meta(audio)

    # Step 3 – riformulazione (se trascrizione disponibile e non già in cache)
    if audio.transcript and needs_refined:
        try:
            log.info("    [Step 3] Riformulazione sobria…")
            audio.transcript_refined = await loop.run_in_executor(
                pool, gm.rephrase_transcript, audio.transcript, sources_text
            )
            log.info("    [Step 3] OK")
        except Exception as exc:
            log.warning("    [Step 3] Errore: %s", exc)
            audio.transcript_refined = ""

    # Salva il file .md
    md_path.write_text(render_audio_md(audio), encoding="utf-8")
    audio.output_path = str(md_path)
    log.info("    [Output] Salvato: %s", md_path)


# ═══════════════════════════════════════════════════════════════════════════
# Cache – carica dati strutturati dal .md esistente
# ═══════════════════════════════════════════════════════════════════════════

def _load_from_cache(audio: AudioInfo, md_path: Path) -> None:
    """
    Ripopola audio con i dati estratti dal file .md esistente.
    Estrae trascrizione, titolo e argomenti per evitare ri-elaborazioni costose.
    I campi non presenti nel .md (summary, key_points, ecc.) restano vuoti:
    la pipeline li salterà o li rigenererà in base ai flag needs_*.
    """
    content = md_path.read_text(encoding="utf-8")
    log.info("    [Cache] File esistente trovato")

    if "## Trascrizione audio" in content:
        audio.transcript = content.split("## Trascrizione audio", 1)[1].strip()
        log.info("    [Cache] Trascrizione caricata (%d caratteri)", len(audio.transcript))

    # Titolo: prima riga H1
    lines = content.splitlines()
    if lines and lines[0].startswith("# "):
        audio.title = lines[0][2:].strip()
        log.info("    [Cache] Titolo: %s", audio.title)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _apply_meta(audio: AudioInfo, meta: dict) -> None:
    audio.title         = meta["title"]
    audio.summary       = meta["summary"]
    audio.topics        = meta["topics"]
    audio.key_points    = meta["key_points"]


def _apply_fallback_meta(audio: AudioInfo) -> None:
    audio.title        = audio.title or Path(audio.audio_path).stem
    audio.content_type = audio.content_type or "altro"
    audio.summary      = audio.summary or "Trascrizione non disponibile — analisi saltata."


def _save_json(sections: list[Section], doc_title: str, output_json: str) -> None:
    data = {
        "doc_title":    doc_title,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sections": [
            {
                "name":   s.name,
                "audios": [
                    {
                        **{k: v for k, v in asdict(a).items() if k != "topics"},
                        "topics": [asdict(t) for t in a.topics],
                    }
                    for a in s.audios
                ],
            }
            for s in sections
        ],
    }
    Path(output_json).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("\n[Pipeline] JSON intermedio → %s", output_json)


def _save_refined(
    sections: list[Section], doc_title: str, generated_at: str, out_root: Path
) -> None:
    content = render_refined_md(sections, doc_title, generated_at)
    (out_root / "final.md").write_text(content, encoding="utf-8")