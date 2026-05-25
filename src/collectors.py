"""
collectors.py
Scansiona la cartella audio/ e costruisce la lista di Section da elaborare.
"""

from pathlib import Path

from src.gemini import AUDIO_EXTS
from src.models import AudioInfo, Section


def collect_sections(audio_dir: str) -> list[Section]:
    """
    Scansiona audio_dir:
    - File nella root    → Section "Generale"
    - Sottocartelle      → una Section per cartella (ordinata alfabeticamente)

    Restituisce la lista di Section, ognuna con i propri AudioInfo pre-popolati.
    """
    folder   = Path(audio_dir)
    sections: list[Section] = []

    # File audio direttamente nella root
    root_files = _audio_files(folder)
    if root_files:
        sections.append(_make_section("Generale", root_files))

    # Una Section per ogni sottocartella
    for subdir in sorted(d for d in folder.iterdir() if d.is_dir()):
        files = _audio_files(subdir)
        if files:
            sections.append(_make_section(subdir.name, files))

    return sections


# ── Helpers ────────────────────────────────────────────────────────────────

def _audio_files(directory: Path) -> list[Path]:
    """Restituisce i file audio ordinati presenti direttamente in directory."""
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )


def _make_section(name: str, files: list[Path]) -> Section:
    section        = Section(name=name)
    section.audios = [
        AudioInfo(audio_path=str(p), filename=p.name, section_name=name)
        for p in files
    ]
    return section
