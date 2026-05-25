"""
renderers.py
Tutto il rendering Markdown:
  - render_audio_md         → file .md per un singolo audio
  - render_refined_md       → TRASCRIZIONI_SOBRIE.md (file aggregato)
  - render_summary_md       → SOMMARIO.md (indice + riepilogo)
"""

from src.models import AudioInfo, Section

# Etichette leggibili per i tipi di contenuto
CONTENT_TYPE_LABELS: dict[str, str] = {
    "lezione":      "📚 Lezione",
    "conferenza":   "🎤 Conferenza",
    "nota_vocale":  "🗒️ Nota vocale",
    "intervista":   "🎙️ Intervista",
    "altro":        "🔊 Audio",
}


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
# Trascrizioni sobrie (file aggregato)
# ═══════════════════════════════════════════════════════════════════════════

def render_refined_md(sections: list[Section], doc_title: str, generated_at: str) -> str:
    """File unico TRASCRIZIONI_SOBRIE.md con tutte le riformulazioni."""
    from pathlib import Path
    from urllib.parse import quote
    
    lines: list[str] = []

    lines.append(f"# {doc_title} — Trascrizioni Sobrie\n")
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


# ═══════════════════════════════════════════════════════════════════════════
# Sommario (indice + riepilogo)
# ═══════════════════════════════════════════════════════════════════════════

def render_summary_md(doc_title: str, sections: list[Section], generated_at: str) -> str:
    """SOMMARIO.md: statistiche, indice con link, riepilogo punti chiave."""
    lines: list[str] = []

    lines.append(f"# {doc_title} — Sommario\n")
    lines.append(f"*Generato il {generated_at}*\n")
    lines.append("---\n")

    # Statistiche aggregate
    total        = sum(len(s.audios) for s in sections)
    type_counts: dict[str, int] = {}
    langs:       set[str]       = set()
    for s in sections:
        for a in s.audios:
            type_counts[a.content_type] = type_counts.get(a.content_type, 0) + 1
            if a.original_lang:
                langs.add(a.original_lang)

    lines.append("## Statistiche\n")
    lines.append("| Campo | Valore |")
    lines.append("|---|---|")
    lines.append(f"| **File audio processati** | {total} |")
    lines.append(f"| **Sezioni** | {len(sections)} |")
    lines.append(f"| **Lingue rilevate** | {', '.join(sorted(langs)) or 'N/D'} |")
    for ctype, count in sorted(type_counts.items()):
        label = CONTENT_TYPE_LABELS.get(ctype, ctype)
        lines.append(f"| **{label}** | {count} |")
    lines.append("")

    # Indice con link relativi
    lines.append("## Indice\n")
    for section in sections:
        lines.append(f"### 📁 {section.name}\n")
        for audio in section.audios:
            label      = CONTENT_TYPE_LABELS.get(audio.content_type, "🔊")
            title_disp = audio.title or audio.filename
            from pathlib import Path
            rel_name   = Path(audio.output_path).name if audio.output_path else audio.filename + ".md"
            link_path  = f"{section.name}/{rel_name}" if section.name != "Generale" else rel_name
            lang_badge = f" `{audio.original_lang}`" if audio.original_lang else ""
            lines.append(f"- {label} [{title_disp}]({link_path}){lang_badge}")
        lines.append("")

    # Riepilogo per sezione
    lines.append("---\n")
    lines.append("## Riepilogo per sezione\n")
    for section in sections:
        lines.append(f"### {section.name}\n")
        for audio in section.audios:
            title_disp = audio.title or audio.filename
            lines.append(f"**{title_disp}**")
            if audio.summary:
                lines.append(audio.summary.split(".")[0].strip() + ".")
            for point in audio.key_points[:3]:
                lines.append(f"- {point}")
            lines.append("")

    return "\n".join(lines)
