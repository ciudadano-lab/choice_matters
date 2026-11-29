import os
from pathlib import Path

from dotenv import load_dotenv


def load_backend_env() -> Path:
    """Load any backend or project .env files that are present."""
    backend_dir = Path(__file__).resolve().parent
    project_root = backend_dir.parent
    env_candidates = [project_root / ".env", backend_dir / ".env"]
    env_path = next((candidate for candidate in env_candidates if candidate.exists()), backend_dir / ".env")

    for candidate in env_candidates:
        if candidate.exists():
            load_dotenv(candidate, override=False)

    return env_path


load_backend_env()

try:
    INTERRUPT_TIMEOUT_SECONDS = int(os.environ.get("INTERRUPT_TIMEOUT_SECONDS", "60"))
except ValueError as error:
    raise ValueError("INTERRUPT_TIMEOUT_SECONDS must be an integer") from error
if INTERRUPT_TIMEOUT_SECONDS <= 0:
    raise ValueError("INTERRUPT_TIMEOUT_SECONDS must be greater than zero")


def get_backend_setting(name: str, default: str = "") -> str:
    return os.environ.get(name, default)
