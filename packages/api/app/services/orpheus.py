from __future__ import annotations

import io
import json
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import Settings

SAMPLE_RATE = 24_000
TOKENS_PER_FRAME = 7
FRAMES_PER_BATCH = 4
EOS_TOKEN_ID = 128258
START_OF_AUDIO_TOKEN_ID = 128257
PROMPT_START_TOKEN_ID = 128259
PROMPT_END_TOKEN_IDS = [128009, 128260]
SNAC_TOKEN_BASE = 128266
CODEBOOK_SIZE = 4096
DEFAULT_VOICES = [
    {"id": "tara", "label": "Tara", "locale": "en", "sort_order": 1},
    {"id": "leah", "label": "Leah", "locale": "en", "sort_order": 2},
    {"id": "jess", "label": "Jess", "locale": "en", "sort_order": 3},
    {"id": "leo", "label": "Leo", "locale": "en", "sort_order": 4},
    {"id": "dan", "label": "Dan", "locale": "en", "sort_order": 5},
    {"id": "mia", "label": "Mia", "locale": "en", "sort_order": 6},
    {"id": "zac", "label": "Zac", "locale": "en", "sort_order": 7},
    {"id": "zoe", "label": "Zoe", "locale": "en", "sort_order": 8},
]


@dataclass
class GenerationResult:
    id: str
    wav_bytes: bytes
    sample_rate: int
    samples: int
    duration_seconds: float
    generation_seconds: float
    realtime_factor: float
    model_id: str
    voice: str
    text: str
    created_at: str


@dataclass(frozen=True)
class HistoryEntry:
    id: str
    text: str
    voice: str
    model_id: str
    sample_rate: int
    samples: int
    duration_seconds: float
    generation_seconds: float
    realtime_factor: float
    created_at: str


class OrpheusTTSService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._load_thread: threading.Thread | None = None
        self._tokenizer = None
        self._model = None
        self._snac_model = None
        self._state = "idle"
        self._last_error: str | None = None
        self._loaded_at: float | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._history_dir = self._settings.output_dir
        self._history_dir.mkdir(parents=True, exist_ok=True)

    @property
    def device(self) -> str:
        return self._device

    def status(self) -> dict[str, str | bool]:
        return {
            "model_id": self._settings.model_id,
            "device": self._device,
            "state": self._state,
            "loaded": self._model is not None and self._snac_model is not None and self._tokenizer is not None,
            "last_error": self._last_error,
        }

    def available_voices(self) -> list[dict[str, str | int]]:
        return DEFAULT_VOICES

    def start_preload(self) -> None:
        if self._state in {"loading", "ready"}:
            return
        self._load_thread = threading.Thread(target=self.preload, name="orpheus-preload", daemon=True)
        self._load_thread.start()

    def preload(self) -> None:
        self._ensure_models_loaded()

    def ensure_ready(self) -> None:
        if self._state == "ready":
            return
        if self._state == "error":
            raise RuntimeError(self._last_error or "Model loading failed.")
        if self._state == "loading":
            raise RuntimeError("Model is still loading. Check /api/health for progress.")
        raise RuntimeError("Model has not started loading yet.")

    def synthesize(
        self,
        text: str,
        voice: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> GenerationResult:
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Text must not be empty.")

        self.ensure_ready()
        generation_started_at = time.perf_counter()
        input_ids = self._format_prompt_input_ids(cleaned_text, voice).to(self._device)
        attention_mask = torch.ones_like(input_ids, device=self._device)
        effective_max_new_tokens = max_new_tokens or self._settings.max_new_tokens
        effective_temperature = temperature if temperature is not None else self._settings.temperature
        effective_top_p = top_p if top_p is not None else self._settings.top_p

        generated_ids = input_ids
        current_attention_mask = attention_mask
        new_tokens_so_far = 0

        with torch.inference_mode():
            while new_tokens_so_far < effective_max_new_tokens:
                step_tokens = min(self._settings.chunk_size, effective_max_new_tokens - new_tokens_so_far)
                next_ids = self._model.generate(
                    input_ids=generated_ids,
                    attention_mask=current_attention_mask,
                    max_new_tokens=step_tokens,
                    do_sample=True,
                    temperature=effective_temperature,
                    top_p=effective_top_p,
                    repetition_penalty=self._settings.repetition_penalty,
                    num_return_sequences=1,
                    eos_token_id=EOS_TOKEN_ID,
                    pad_token_id=EOS_TOKEN_ID,
                    use_cache=True,
                )

                produced = next_ids.shape[1] - generated_ids.shape[1]
                generated_ids = next_ids

                if produced > 0:
                    pad = torch.ones(
                        (current_attention_mask.shape[0], produced),
                        dtype=current_attention_mask.dtype,
                        device=current_attention_mask.device,
                    )
                    current_attention_mask = torch.cat([current_attention_mask, pad], dim=1)

                new_tokens_so_far += max(produced, 0)
                if produced == 0:
                    break
                if (generated_ids[:, -1] == EOS_TOKEN_ID).all().item():
                    break

        generated_suffix = generated_ids[:, input_ids.shape[1] :]
        audio = self._tokens_to_audio(generated_suffix[0])
        if audio.size == 0:
            raise RuntimeError("The model did not produce any audio tokens.")

        wav_bytes = self._to_wav_bytes(audio)
        duration_seconds = float(audio.shape[0] / SAMPLE_RATE)
        generation_seconds = time.perf_counter() - generation_started_at
        realtime_factor = generation_seconds / duration_seconds if duration_seconds > 0 else 0.0
        result = GenerationResult(
            id=self._new_generation_id(),
            wav_bytes=wav_bytes,
            sample_rate=SAMPLE_RATE,
            samples=int(audio.shape[0]),
            duration_seconds=duration_seconds,
            generation_seconds=generation_seconds,
            realtime_factor=realtime_factor,
            model_id=self._settings.model_id,
            voice=voice,
            text=cleaned_text,
            created_at=datetime.now(UTC).isoformat(),
        )
        self._persist_generation(result)
        return result

    def list_history(self) -> list[HistoryEntry]:
        entries: list[HistoryEntry] = []
        for metadata_path in sorted(self._history_dir.glob("*.json"), reverse=True):
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            entries.append(
                HistoryEntry(
                    id=payload["id"],
                    text=payload["text"],
                    voice=payload["voice"],
                    model_id=payload["model_id"],
                    sample_rate=payload["sample_rate"],
                    samples=payload["samples"],
                    duration_seconds=payload.get("duration_seconds", payload["samples"] / payload["sample_rate"]),
                    generation_seconds=payload.get("generation_seconds", 0.0),
                    realtime_factor=payload.get("realtime_factor", 0.0),
                    created_at=payload["created_at"],
                )
            )
        return entries

    def read_history_audio(self, generation_id: str) -> bytes:
        wav_path = self._wav_path(generation_id)
        if not wav_path.exists():
            raise FileNotFoundError(generation_id)
        return wav_path.read_bytes()

    def _persist_generation(self, result: GenerationResult) -> None:
        self._wav_path(result.id).write_bytes(result.wav_bytes)
        self._metadata_path(result.id).write_text(
            json.dumps(
                {
                    "id": result.id,
                    "text": result.text,
                    "voice": result.voice,
                    "model_id": result.model_id,
                    "sample_rate": result.sample_rate,
                    "samples": result.samples,
                    "duration_seconds": result.duration_seconds,
                    "generation_seconds": result.generation_seconds,
                    "realtime_factor": result.realtime_factor,
                    "created_at": result.created_at,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _new_generation_id(self) -> str:
        return datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]

    def _metadata_path(self, generation_id: str) -> Path:
        return self._history_dir / f"{generation_id}.json"

    def _wav_path(self, generation_id: str) -> Path:
        return self._history_dir / f"{generation_id}.wav"

    def _ensure_models_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None and self._snac_model is not None:
            return

        with self._lock:
            if self._model is not None and self._tokenizer is not None and self._snac_model is not None:
                return

            self._state = "loading"
            self._last_error = None
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self._settings.model_id,
                    token=self._settings.hf_token,
                    trust_remote_code=True,
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self._settings.model_id,
                    token=self._settings.hf_token,
                    trust_remote_code=True,
                    dtype=self._dtype,
                )
                self._model.to(self._device)
                self._model.eval()
                if self._device == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True

                self._snac_model = SNAC.from_pretrained(self._settings.snac_model_id)
                self._snac_model.to(self._device)
                self._snac_model.eval()
                self._loaded_at = time.time()
                self._state = "ready"
            except Exception as exc:
                self._tokenizer = None
                self._model = None
                self._snac_model = None
                self._state = "error"
                self._last_error = str(exc)
                raise

    def _format_prompt_input_ids(self, text: str, voice: str) -> torch.Tensor:
        formatted_text = f"{voice}: {text}"
        prompt_ids = self._tokenizer(formatted_text, return_tensors="pt").input_ids
        start_token = torch.tensor([[PROMPT_START_TOKEN_ID]], dtype=torch.int64)
        end_tokens = torch.tensor([PROMPT_END_TOKEN_IDS], dtype=torch.int64)
        return torch.cat([start_token, prompt_ids, end_tokens], dim=1)

    def _convert_to_audio(self, buffer: list[int]) -> np.ndarray:
        if not buffer:
            return np.array([], dtype=np.int16)

        full_frame_length = (len(buffer) // TOKENS_PER_FRAME) * TOKENS_PER_FRAME
        if full_frame_length == 0:
            return np.array([], dtype=np.int16)
        if full_frame_length != len(buffer):
            buffer = buffer[:full_frame_length]

        frames = np.array(buffer, dtype=np.int64).reshape(-1, TOKENS_PER_FRAME)
        layer_1 = frames[:, 0]
        layer_2 = np.stack(
            [
                frames[:, 1] - CODEBOOK_SIZE,
                frames[:, 4] - (4 * CODEBOOK_SIZE),
            ],
            axis=1,
        ).reshape(-1)
        layer_3 = np.stack(
            [
                frames[:, 2] - (2 * CODEBOOK_SIZE),
                frames[:, 3] - (3 * CODEBOOK_SIZE),
                frames[:, 5] - (5 * CODEBOOK_SIZE),
                frames[:, 6] - (6 * CODEBOOK_SIZE),
            ],
            axis=1,
        ).reshape(-1)

        codes_0 = torch.from_numpy(layer_1).unsqueeze(0).long().to(self._device)
        codes_1 = torch.from_numpy(layer_2).unsqueeze(0).long().to(self._device)
        codes_2 = torch.from_numpy(layer_3).unsqueeze(0).long().to(self._device)

        with torch.no_grad():
            audio = self._snac_model.decode([codes_0, codes_1, codes_2])

        audio_np = audio.squeeze().detach().cpu().numpy()
        if len(audio_np) == 0:
            return np.array([], dtype=np.int16)

        if audio_np.max() > 1.0 or audio_np.min() < -1.0:
            audio_np = np.clip(audio_np, -1.0, 1.0)
        return np.int16(audio_np * 32767)

    def _tokens_to_audio(self, token_ids: torch.Tensor) -> np.ndarray:
        flat_ids = token_ids.detach().to("cpu").tolist()

        if START_OF_AUDIO_TOKEN_ID in flat_ids:
            start_index = max(index for index, token_id in enumerate(flat_ids) if token_id == START_OF_AUDIO_TOKEN_ID)
            flat_ids = flat_ids[start_index + 1 :]

        filtered_ids = [token_id for token_id in flat_ids if token_id != EOS_TOKEN_ID and token_id >= SNAC_TOKEN_BASE]
        if not filtered_ids:
            return np.array([], dtype=np.int16)

        frame_count = len(filtered_ids) // TOKENS_PER_FRAME
        if frame_count == 0:
            return np.array([], dtype=np.int16)

        trimmed_ids = filtered_ids[: frame_count * TOKENS_PER_FRAME]
        snac_codes = [token_id - SNAC_TOKEN_BASE for token_id in trimmed_ids]

        audio_chunks: list[np.ndarray] = []
        batch_size = FRAMES_PER_BATCH * TOKENS_PER_FRAME
        for index in range(0, len(snac_codes), batch_size):
            chunk = self._convert_to_audio(snac_codes[index : index + batch_size])
            if len(chunk) > 0:
                audio_chunks.append(chunk)

        if not audio_chunks:
            return np.array([], dtype=np.int16)
        return np.concatenate(audio_chunks)

    def _to_wav_bytes(self, audio: np.ndarray) -> bytes:
        buffer = io.BytesIO()
        sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return buffer.getvalue()
