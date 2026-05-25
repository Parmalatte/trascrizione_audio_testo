"""
models.py
Strutture dati condivise dall'intera pipeline.
"""
from dataclasses import dataclass, field


@dataclass
class Topic:
    """Argomento/sezione tematica rilevata nell'audio."""
    title:       str = ""
    time_range:  str = ""   # es. "00:00 - 08:30"
    description: str = ""


@dataclass
class AudioInfo:
    audio_path:  str
    filename:    str
    section_name: str = ""

    # Step 1 – trascrizione grezza
    transcript:    str = ""

    # Step 2 – analisi strutturata
    title:         str = ""
    summary:       str = ""
    topics:        list = field(default_factory=list)   # list[Topic]
    key_points:    list = field(default_factory=list)
    output_path:   str = ""

    # Step 3 – trascrizione riformulata
    transcript_refined: str = ""


@dataclass
class Section:
    name:   str
    audios: list = field(default_factory=list)   # list[AudioInfo]
