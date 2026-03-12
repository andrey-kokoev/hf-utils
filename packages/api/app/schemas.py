from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    voice: str = Field(default="tara", min_length=1, max_length=64)
    max_new_tokens: int | None = Field(default=None, ge=32, le=4096)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)


class ServiceStatus(BaseModel):
    model_id: str
    device: str
    state: str
    loaded: bool
    last_error: str | None = None


class VoiceOption(BaseModel):
    id: str
    label: str
    locale: str
    sort_order: int


class VoiceList(BaseModel):
    voices: list[VoiceOption]
    default_voice: str


class GenerationDefaults(BaseModel):
    max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
    chunk_size: int


class HistoryEntry(BaseModel):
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
    audio_url: str
    download_url: str


class HistoryList(BaseModel):
    entries: list[HistoryEntry]
