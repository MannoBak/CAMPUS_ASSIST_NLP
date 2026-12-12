"""Utilitaires partagés de traçabilité, reproductibilité et normalisation."""

from __future__ import annotations

import hashlib
import os
import platform
import random
import shutil
import subprocess
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = ROOT_DIR / "data" / "Dataset_CAMPUS_ASSIST.csv"
DEFAULT_DB_PATH = ROOT_DIR / "database" / "campus_assist.db"


def strip_accents(text: str) -> str:
    """Supprime les diacritiques Unicode pour normaliser des étiquettes."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_repondabilite(value: str | None) -> str:
    """Normalise les variantes d'annotation de répondabilité."""
    cleaned = strip_accents(str(value or "").strip().lower())
    if cleaned in {"repondable", "oui", "1", "true"}:
        return "repondable"
    if cleaned in {"non repondable", "non_repondable", "non", "0", "false"}:
        return "non_repondable"
    return cleaned or "inconnu"


def set_global_seed(seed: int = 42) -> None:
    """Fixe les graines aléatoires Python et NumPy (et PyTorch si disponible)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_file_sha256(path: Path = DEFAULT_CSV_PATH) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier pour la traçabilité."""
    if not path.exists():
        return "missing"
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit() -> str:
    """Retourne le hash court du commit Git courant si disponible."""
    git_bin = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
    if not Path(git_bin).exists() and shutil.which("git") is None:
        return "unknown"
    try:
        out = subprocess.check_output(
            [git_bin, "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_runtime_metadata(seed: int | None = 42) -> dict:
    """Collecte les métadonnées d'environnement pour les rapports expérimentaux."""
    device = "cpu"
    torch_version = None
    try:
        import torch

        torch_version = torch.__version__
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "device": device,
        "torch_version": torch_version,
        "csv_sha256": get_file_sha256(DEFAULT_CSV_PATH),
        "seed": seed,
    }


def get_process_rss_mb() -> float | None:
    """Retourne la mémoire résidente (RSS) en Mo si psutil ou WinAPI est accessible."""
    try:
        import psutil  # type: ignore

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except ImportError:
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(pmc), pmc.cb
                ):
                    return round(pmc.WorkingSetSize / (1024 * 1024), 2)
            except Exception:
                return None
    return None
