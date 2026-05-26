"""
renderers.py
Tutto il rendering Markdown:
  - render_audio_md         → file .md per un singolo audio
  - render_refined_md       → final.md (file aggregato)
"""

from src.models import AudioInfo, Section


# ═══════════════════════════════════════════════════════════════════════════
# File per singolo audio
# ═══════════════════════════════════════════════════════════════════════════

def render_audio_md(audio: AudioInfo) -> str:
    """Markdown per un singolo file audio (trascrizione letterale + argomenti)."""
    from urllib.parse import quote
    
    lines: list[str] = []

    lines.append(f"# {audio.title or audio.filename}\n")

    if audio.topics:
        lines.append("## Argomenti trattati\n")
        for topic in audio.topics:
            tr = f" ({topic.time_range})" if topic.time_range and topic.time_range != "N/D" else ""
            lines.append(f"- **{topic.title}**{tr}")
            if topic.description:
                lines.append(f"  {topic.description}")
        lines.append("")

    if audio.transcript:
        lines.append("## Trascrizione audio\n")
        lines.append(audio.transcript)
        lines.append("")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# Trascrizioni formali (file aggregato)
# ═══════════════════════════════════════════════════════════════════════════

def render_refined_md(sections: list[Section], doc_title: str, generated_at: str) -> str:
    """File unico final.md con tutte le riformulazioni."""
    from pathlib import Path
    from urllib.parse import quote
    
    lines: list[str] = []

    lines.append(f"# {doc_title} — Trascrizioni Formali\n")
    lines.append("---\n")

    for section in sections:
        # Intestazione della sezione
        if section.name != "Generale":
            lines.append(f"## {section.name}\n")
        
        for audio in section.audios:
            lines.append(f"### {audio.title or audio.filename}\n")
            
            # Riferimento al file .md della trascrizione letterale (con URL encoding per spazi)
            stem = Path(audio.filename).stem
            stem_encoded = quote(stem, safe='')
            if section.name == "Generale":
                file_ref = f"{stem_encoded}.md"
            else:
                section_encoded = quote(section.name, safe='')
                file_ref = f"{section_encoded}/{stem_encoded}.md"
            lines.append(f"📄 [Trascrizione letterale]({file_ref})\n")
            
            # Testo riformulato
            if audio.transcript_refined:
                lines.append(audio.transcript_refined)
            else:
                lines.append("*Trascrizione sobria non disponibile.*")
            lines.append("\n---\n")

    return "\n".join(lines)