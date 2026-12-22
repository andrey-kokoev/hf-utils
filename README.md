# HF-Utils

A pnpm monorepo for HuggingFace utilities and experiments.

## Status

The supported path in this repo is the FastAPI + Vite app under `packages/api` and `packages/web`.

The legacy Jupyter notebooks are currently experimental and are not considered a working/supported runtime inside this repository.

## Packages

### `packages/api`

FastAPI backend for Orpheus TTS generation, prompt persistence, replayable WAV history, and GPU-backed local inference.

### `packages/web`

Vite frontend for submitting prompts, selecting voices, controlling generation length/sampling, previewing decoded WAVs, and replaying saved runs.

### Legacy notebooks

The old notebook packages remain in the repo for reference only. They are not the recommended workflow and may not run correctly in the current project setup.

## Prerequisites

### System Requirements
- **Python**: 3.10+ (tested with 3.10, 3.11, 3.12)
- **RAM**: 8GB+ (SNAC model loading + inference overhead)
- **GPU** (optional): Accelerates model inference and SNAC decoding

### HuggingFace Account
1. Create account at https://huggingface.co
2. Accept model licenses:
   - [`papacliff/orpheus-3b-0.1-ft-ru`](https://huggingface.co/papacliff/orpheus-3b-0.1-ft-ru) - Russian Orpheus finetuned model
   - [`hubertsiuzdak/snac_24khz`](https://huggingface.co/hubertsiuzdak/snac_24khz) - SNAC audio codec
3. Generate a **fine-grained read token** at https://huggingface.co/settings/tokens
   - Scopes: `repo.content.read`, `inference-api`

## Setup

### 1. Install Dependencies
```bash
cd /home/andrey/src/hf-utils

# uv automatically manages the environment from pyproject.toml
uv sync
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env and paste your HuggingFace token
```

### 3. Run the App

Use the VS Code task:

```bash
App: Reset And Start
```

Or start the services manually:

```bash
powershell -ExecutionPolicy Bypass -File packages/api/start-api.ps1
pnpm --dir packages/web dev
```

The web UI defaults to `http://127.0.0.1:5173` and the API defaults to `http://127.0.0.1:8000`.

## App Features

- local Orpheus inference through FastAPI
- replayable prompt/output history persisted on disk
- browser-side WAV inspection and waveform preview
- voice selection and generation controls in the UI

## Technical Details

### Model Pipeline
1. **Orpheus-3B-FT-RU** (decoder-only LLM)
   - Input: `{voice}: {text}` prompt
   - Output: Stream of `<custom_token_N>` audio tokens
   - 1B parameters, finetuned on Russian speech corpus

2. **SNAC Audio Codec** (hubertsiuzdak/snac_24khz)
   - 3 codebook levels: 1, 2, 4 tokens per frame = 7 tokens total
   - De-interleaved decoding for temporal resolution
   - Output: 24kHz PCM audio

### Token Format
- Input prompt: `[128259] + tokenized_text + [128009, 128260]`
- Generated tokens: `<custom_token_N>` where N ∈ [0, 2047]
- Streaming: Process 28 tokens at a time (4 audio frames)

## Troubleshooting

### Model Download Issues
If model download hangs, check:
```bash
# Verify token
huggingface-cli login --token $HF_TOKEN

# Check disk space
df -h
```

### SNAC Decode Errors
- Ensure buffer is de-interleaved correctly (1+2+4 token layout)
- Check audio_slice is not empty before calling .max()/.min()

### Inference Timeout
- Increase `max_new_tokens` (default 1024)
- Use shorter input text for testing
- Check HF Inference API status

## Dependencies

Core backend packages:
- `fastapi`
- `uvicorn`
- `transformers`
- `snac`
- `torch`
- `soundfile`

Core frontend packages:
- `vite`
- `vue`

## License

Earlier Apache-2.0 grants remain valid. Policy B applies only to qualifying
new contributions. It excludes Anthropic and prohibits direct or indirect
submission of covered material to Anthropic services, including Claude and
Claude Code. See [LICENSE](LICENSE) for the baseline, scope and exceptions.
