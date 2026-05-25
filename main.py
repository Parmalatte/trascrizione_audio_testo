"""
main.py
Entry point CLI dell'Audio Documentation Generator.

Priorità parametri: flag CLI → variabile .env / ambiente → valore di default.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

try:
    from google import genai                            # noqa: F401 – verifica dipendenza
    from google.genai import types as genai_types      # noqa: F401
except ImportError as exc:
    print(f"[ERRORE] Dipendenza mancante: {exc}")
    print("Installa con:  pip install google-genai python-dotenv")
    sys.exit(1)

from config.settings import Settings
import src.pipeline as pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Genera un Markdown per ogni audio + sommario finale (pipeline multilingua)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Variabili .env supportate:
  GEMINI_API_KEY     Chiave API Gemini        (obbligatoria)
  AUDIO_DIR          Cartella audio           (default: ./audio)
  FONTI_DIR          Cartella fonti           (default: ./fonti)
  DOC_TITLE          Titolo del progetto      (obbligatorio)
  OUTPUT_DIR         Cartella output          (default: ./output)
  OUTPUT_JSON        File JSON intermedio     (default: audio_data.json)

Formati audio supportati: .mp3  .wav  .m4a  .ogg  .flac  .aac  .opus  .webm
Formati fonti supportati: .txt  .md  .markdown  .csv  .json  .rst  .pdf

Pipeline per ogni audio (caching intelligente — skip se file .md esiste):
  1. Rilevamento lingua + trascrizione fedele nella lingua originale
  2. Analisi strutturata in italiano (argomenti con timecode, punti chiave)
  3. Riformulazione sobria della trascrizione

Output:
  output/<sezione>/<nome>.md         — trascrizione + argomenti per ogni audio
  output/TRASCRIZIONI_SOBRIE.md      — tutte le riformulazioni in un documento
  output/SOMMARIO.md                 — indice con link e riepilogo per sezione
        """,
    )
    parser.add_argument("--audio",       default=None, help="Cartella con i file audio")
    parser.add_argument("--fonti",       default=None, help="Cartella con documenti di contesto")
    parser.add_argument("--doc-title",   default=None, help="Titolo del progetto/documento")
    parser.add_argument("--output-dir",  default=None, help="Cartella di output per i .md")
    parser.add_argument("--output-json", default=None, help="File JSON intermedio")
    parser.add_argument("--gemini-key",  default=None, help="Chiave API Gemini")
    return parser


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    gemini_key  = args.gemini_key  or Settings.GEMINI_API_KEY
    audio_dir   = args.audio       or Settings.AUDIO_DIR
    fonti_dir   = args.fonti       or Settings.FONTI_DIR
    doc_title   = args.doc_title   or Settings.DOC_TITLE
    output_dir  = args.output_dir  or Settings.OUTPUT_DIR
    output_json = args.output_json or Settings.OUTPUT_JSON

    if not gemini_key:
        parser.error("Chiave Gemini non trovata. Usa --gemini-key o GEMINI_API_KEY nel .env")
    if not doc_title:
        parser.error("Titolo mancante. Usa --doc-title o DOC_TITLE nel .env")
    if not Path(audio_dir).exists():
        parser.error(f"Cartella audio '{audio_dir}' non trovata.")

    log = logging.getLogger("audio_doc")
    log.info("[Config] Titolo:     %s", doc_title)
    log.info("[Config] Audio dir:  %s", audio_dir)
    log.info("[Config] Output dir: %s", output_dir)

    asyncio.run(pipeline.run(
        audio_source=audio_dir,
        sources_dir=fonti_dir,
        doc_title=doc_title,
        output_dir=output_dir,
        output_json=output_json,
        gemini_api_key=gemini_key,
    ))


if __name__ == "__main__":
    main()
