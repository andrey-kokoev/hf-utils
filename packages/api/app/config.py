from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


def _find_repo_env(start: Path) -> Path | None:
    for base in [start, *start.parents]:
        env_path = base / ".env"
        if env_path.exists():
            return env_path
    return None


def _read_env_file(start: Path) -> dict[str, str]:
    env_path = _find_repo_env(start)
    if env_path is None:
        return {}
    values = dotenv_values(env_path)
    return {key: value for key, value in values.items() if value is not None}


@dataclass(frozen=True)
class Settings:
    hf_token: str
    model_id: str
    snac_model_id: str
    output_dir: Path
    host: str
    port: int
    cors_origins: list[str]
    default_voice: str
    max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
    chunk_size: int


def load_settings() -> Settings:
    env = _read_env_file(Path(__file__).resolve())
    hf_token = os.getenv("HF_TOKEN") or env.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN is not set. Add it to the environment or the repo .env file.")
    os.environ["HF_TOKEN"] = hf_token

    cors = os.getenv("APP_CORS_ORIGINS") or env.get("APP_CORS_ORIGINS") or "http://127.0.0.1:5173,http://localhost:5173"
    package_root = Path(__file__).resolve().parents[1]
    output_dir = Path(os.getenv("APP_OUTPUT_DIR") or env.get("APP_OUTPUT_DIR") or (package_root / "data" / "history"))

    return Settings(
        hf_token=hf_token,
        model_id=os.getenv("ORPHEUS_MODEL_ID") or env.get("ORPHEUS_MODEL_ID") or "canopylabs/orpheus-3b-0.1-ft",
        snac_model_id=os.getenv("SNAC_MODEL_ID") or env.get("SNAC_MODEL_ID") or "hubertsiuzdak/snac_24khz",
        output_dir=output_dir,
        host=os.getenv("APP_HOST") or env.get("APP_HOST") or "0.0.0.0",
        port=int(os.getenv("APP_PORT") or env.get("APP_PORT") or "8000"),
        cors_origins=[origin.strip() for origin in cors.split(",") if origin.strip()],
        default_voice=os.getenv("ORPHEUS_DEFAULT_VOICE") or env.get("ORPHEUS_DEFAULT_VOICE") or "tara",
        max_new_tokens=int(os.getenv("ORPHEUS_MAX_NEW_TOKENS") or env.get("ORPHEUS_MAX_NEW_TOKENS") or "450"),
        temperature=float(os.getenv("ORPHEUS_TEMPERATURE") or env.get("ORPHEUS_TEMPERATURE") or "0.6"),
        top_p=float(os.getenv("ORPHEUS_TOP_P") or env.get("ORPHEUS_TOP_P") or "0.95"),
        repetition_penalty=float(
            os.getenv("ORPHEUS_REPETITION_PENALTY") or env.get("ORPHEUS_REPETITION_PENALTY") or "1.1"
        ),
        chunk_size=int(os.getenv("ORPHEUS_CHUNK_SIZE") or env.get("ORPHEUS_CHUNK_SIZE") or "120"),
    )
