"""
Configuration settings per Audio Documentation Generator.
Carica da .env o variabili di ambiente con fallback ai default.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class Settings:
    """Configurazione centralizzata dell'applicazione."""
    
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    AUDIO_DIR = os.getenv("AUDIO_DIR", "./data/audio")
    FONTI_DIR = os.getenv("FONTI_DIR", "./data/fonti")
    DOC_TITLE = os.getenv("DOC_TITLE", "")
    OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
    OUTPUT_JSON = os.getenv("OUTPUT_JSON", "./data/audio_data.json")
