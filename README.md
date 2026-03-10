# HF-Utils

A pnpm monorepo for HuggingFace utilities and experiments.

## Packages

### `@hf-utils/tts`

Russian text-to-speech using Orpheus-3B via HuggingFace Inference API. The notebook generates audio tokens via the finetuned model and decodes them to 24kHz PCM audio using SNAC.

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

### 3. Run the Notebook

**Option A: Direct Jupyter (recommended)**
```bash
cd packages/tts
uv run jupyter notebook orpheus_ru.ipynb
```

**Option B: VSCode**
- Open `packages/tts/orpheus_ru.ipynb` in VSCode
- VSCode will auto-detect the uv environment
- Select the detected kernel when prompted

**Option C: Manual environment**
```bash
# If you prefer to manually activate:
source .venv/bin/activate
cd packages/tts
jupyter notebook orpheus_ru.ipynb
```

**Note:** `uv run` automatically runs commands in the project environment — no manual activation needed.

## Notebook Walkthrough

The notebook has 6 executable cells:

1. **Install Dependencies** - pip install required packages
2. **Configuration** - Load HF_TOKEN and set model ID
3. **Prompt Formatting** - Tokenizer setup + voice prefix handling
4. **SNAC Decoder Helpers** - Audio codec functions for token→audio conversion
5. **Inference** - Stream tokens from Orpheus model via HuggingFace API
6. **Demo** - Generate Russian speech and play in notebook

### Example Usage
```python
text = "Привет! Это тест системы синтеза речи на русском языке."
audio = generate_speech(text, voice="tara")
# Audio output: 24kHz PCM, int16 format
```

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
- Input prompt: `[128259] + tokenized_text + [128009, 128260, 128261, 128257]`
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

Core packages (see `packages/tts/package.json`):
- `huggingface_hub` - Inference API client
- `transformers` - Tokenizer loading
- `snac` - Audio codec
- `numpy` - Array operations
- `soundfile` - WAV file I/O
- `ipython` - Notebook display

## License

See LICENSE file in root directory.
