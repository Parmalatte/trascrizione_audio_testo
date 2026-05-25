"""
sources.py
Lettura dei documenti di contesto dalla cartella fonti/.
Formati supportati: .txt, .md, .markdown, .csv, .json, .rst, .pdf
"""

import logging
from pathlib import Path

log = logging.getLogger("audio_doc.sources")

_TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".json", ".rst"}

try:
    from pypdf import PdfReader
    _PDF_AVAILABLE = True
except ImportError:
    PdfReader       = None
    _PDF_AVAILABLE  = False


def load_sources(sources_dir: str) -> str:
    """
    Legge tutti i file di testo e PDF in sources_dir.
    Restituisce il testo concatenato da usare come contesto per Gemini,
    oppure stringa vuota se la cartella non esiste o è vuota.
    """
    folder = Path(sources_dir)
    if not folder.exists():
        log.warning("[Fonti] '%s' non trovata – nessun contesto aggiunto.", sources_dir)
        return ""

    parts: list[str] = []

    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue

        ext = path.suffix.lower()

        if ext in _TEXT_EXTS:
            _read_text_file(path, parts)
        elif ext == ".pdf":
            _read_pdf_file(path, parts)

    if not parts:
        log.info("[Fonti] Nessun documento trovato in '%s'.", sources_dir)
        return ""

    combined = "\n\n".join(parts)
    log.info("[Fonti] %d caratteri totali da %d file.", len(combined), len(parts))
    return combined


def _read_text_file(path: Path, parts: list[str]) -> None:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if content:
            parts.append(f"=== {path.name} ===\n{content}")
            log.info("  [Fonti] %s (%d caratteri)", path.name, len(content))
    except Exception as exc:
        log.warning("  [Fonti] Errore lettura %s: %s", path.name, exc)


def _read_pdf_file(path: Path, parts: list[str]) -> None:
    if not _PDF_AVAILABLE:
        log.warning("  [Fonti] %s – pypdf non installato. Installa: pip install pypdf", path.name)
        return
    try:
        reader     = PdfReader(str(path))
        page_texts = [p.extract_text() for p in reader.pages if p.extract_text()]
        if page_texts:
            content = "\n".join(page_texts).strip()
            parts.append(f"=== {path.name} ===\n{content}")
            log.info("  [Fonti] %s (%d caratteri, %d pagine)",
                     path.name, len(content), len(reader.pages))
    except Exception as exc:
        log.warning("  [Fonti] Errore lettura PDF %s: %s", path.name, exc)
