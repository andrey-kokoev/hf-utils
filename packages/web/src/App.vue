<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");
const themeStorageKey = "orpheus-theme";
type VoiceOption = {
  id: string;
  label: string;
  locale: string;
  sort_order: number;
};
type HistoryEntry = {
  id: string;
  text: string;
  voice: string;
  model_id: string;
  sample_rate: number;
  samples: number;
  duration_seconds: number;
  generation_seconds: number;
  realtime_factor: number;
  created_at: string;
  audio_url: string;
  download_url: string;
};

const voices = ref<VoiceOption[]>([]);
const historyEntries = ref<HistoryEntry[]>([]);
const defaultVoice = ref("tara");
const selectedVoice = ref("tara");
const text = ref("The goal is not to provide a general integration platform, but to make sure each zone can continue operating safely, durably, and independently when the other side is slow, partitioned, or unavailable.");
const maxNewTokens = ref(450);
const temperature = ref(0.6);
const topP = ref(0.95);
const isLoading = ref(false);
const error = ref("");
const audioUrl = ref("");
const sampleRate = ref<number | null>(null);
const waveformPath = ref("");
const waveformFrames = ref<number | null>(null);
const waveformDuration = ref<number | null>(null);
const waveformPeak = ref<number | null>(null);
const generationSeconds = ref<number | null>(null);
const realtimeFactor = ref<number | null>(null);
const backendState = ref("idle");
const backendLoaded = ref(false);
const backendDevice = ref("unknown");
const backendError = ref("");
const theme = ref<"light" | "dark">("dark");
let healthPollHandle: number | null = null;

const canSubmit = computed(
  () => text.value.trim().length > 0 && !isLoading.value && backendLoaded.value && backendState.value === "ready",
);

const themeLabel = computed(() => (theme.value === "dark" ? "Dark" : "Light"));

function applyTheme(nextTheme: "light" | "dark") {
  theme.value = nextTheme;
  document.documentElement.dataset.theme = nextTheme;
  window.localStorage.setItem(themeStorageKey, nextTheme);
}

function toggleTheme() {
  applyTheme(theme.value === "dark" ? "light" : "dark");
}

function revokeAudioUrl() {
  if (audioUrl.value) {
    URL.revokeObjectURL(audioUrl.value);
    audioUrl.value = "";
  }
}

function resetWaveform() {
  waveformPath.value = "";
  waveformFrames.value = null;
  waveformDuration.value = null;
  waveformPeak.value = null;
  generationSeconds.value = null;
  realtimeFactor.value = null;
}

function formatApiErrorDetail(detail: unknown): string {
  if (typeof detail === "string") {
    return detail;
  }

  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (typeof item === "string") {
          return item;
        }
        if (item && typeof item === "object") {
          const record = item as { msg?: unknown; loc?: unknown };
          const message = typeof record.msg === "string" ? record.msg : JSON.stringify(item);
          const location = Array.isArray(record.loc) ? record.loc.join(".") : "";
          return location ? `${location}: ${message}` : message;
        }
        return String(item);
      })
      .join(" | ");
  }

  if (detail && typeof detail === "object") {
    return JSON.stringify(detail);
  }

  return String(detail);
}

function normalizeInteger(value: number, fallback: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return fallback;
  }
  return Math.min(max, Math.max(min, Math.round(value)));
}

function normalizeFloat(value: number, fallback: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return fallback;
  }
  return Math.min(max, Math.max(min, value));
}

async function fetchVoices() {
  const response = await fetch(`${apiBaseUrl}/api/voices`);
  if (!response.ok) {
    throw new Error(`Voice lookup failed with ${response.status}`);
  }
  const payload = (await response.json()) as { voices: VoiceOption[]; default_voice: string };
  voices.value = payload.voices;
  defaultVoice.value = payload.default_voice;
  selectedVoice.value = payload.default_voice;
}

async function fetchHealth() {
  const response = await fetch(`${apiBaseUrl}/api/health`);
  if (!response.ok) {
    throw new Error(`Health check failed with ${response.status}`);
  }
  const payload = (await response.json()) as {
    model_id: string;
    device: string;
    state: string;
    loaded: boolean;
    last_error: string | null;
  };
  backendState.value = payload.state;
  backendLoaded.value = payload.loaded;
  backendDevice.value = payload.device;
  backendError.value = payload.last_error ?? "";
}

async function fetchHistory() {
  const response = await fetch(`${apiBaseUrl}/api/history`);
  if (!response.ok) {
    throw new Error(`History lookup failed with ${response.status}`);
  }
  const payload = (await response.json()) as { entries: HistoryEntry[] };
  historyEntries.value = payload.entries;
}

async function fetchGenerationDefaults() {
  const response = await fetch(`${apiBaseUrl}/api/generation-defaults`);
  if (!response.ok) {
    throw new Error(`Generation defaults lookup failed with ${response.status}`);
  }
  const payload = (await response.json()) as {
    max_new_tokens: number;
    temperature: number;
    top_p: number;
  };
  maxNewTokens.value = payload.max_new_tokens;
  temperature.value = payload.temperature;
  topP.value = payload.top_p;
}

function openHistoryAudio(entry: HistoryEntry) {
  sampleRate.value = entry.sample_rate;
  generationSeconds.value = entry.generation_seconds;
  realtimeFactor.value = entry.realtime_factor;
  error.value = "";
  revokeAudioUrl();
  audioUrl.value = `${apiBaseUrl}${entry.audio_url}`;
}

async function inspectAudio(url: string) {
  const response = await fetch(url);
  const buffer = await response.arrayBuffer();
  const audioContext = new AudioContext();

  try {
    const decoded = await audioContext.decodeAudioData(buffer.slice(0));
    const channel = decoded.getChannelData(0);
    const bucketCount = 96;
    const bucketSize = Math.max(1, Math.floor(channel.length / bucketCount));
    const points: string[] = [];
    let peak = 0;

    for (let index = 0; index < bucketCount; index += 1) {
      const start = index * bucketSize;
      const end = Math.min(channel.length, start + bucketSize);
      let localPeak = 0;
      for (let sampleIndex = start; sampleIndex < end; sampleIndex += 1) {
        const amplitude = Math.abs(channel[sampleIndex] ?? 0);
        if (amplitude > localPeak) {
          localPeak = amplitude;
        }
      }
      peak = Math.max(peak, localPeak);
      const x = (index / (bucketCount - 1)) * 100;
      const y = 50 - localPeak * 42;
      points.push(`${x},${y}`);
    }

    waveformPath.value = points.join(" ");
    waveformFrames.value = decoded.length;
    waveformDuration.value = decoded.duration;
    waveformPeak.value = peak;
    sampleRate.value = decoded.sampleRate;
  } finally {
    void audioContext.close();
  }
}

function startHealthPolling() {
  if (healthPollHandle !== null) {
    window.clearInterval(healthPollHandle);
  }
  healthPollHandle = window.setInterval(async () => {
    try {
      await fetchHealth();
      if (backendState.value === "ready" || backendState.value === "error") {
        if (healthPollHandle !== null) {
          window.clearInterval(healthPollHandle);
          healthPollHandle = null;
        }
      }
    } catch (cause) {
      backendError.value = cause instanceof Error ? cause.message : "Health check failed";
    }
  }, 3000);
}

async function submit() {
  if (!canSubmit.value) {
    return;
  }

  error.value = "";
  isLoading.value = true;
  sampleRate.value = null;
  resetWaveform();
  revokeAudioUrl();

  try {
    const requestMaxNewTokens = normalizeInteger(maxNewTokens.value, 450, 32, 4096);
    const requestTemperature = normalizeFloat(temperature.value, 0.6, 0, 2);
    const requestTopP = normalizeFloat(topP.value, 0.95, 0.05, 1);
    maxNewTokens.value = requestMaxNewTokens;
    temperature.value = requestTemperature;
    topP.value = requestTopP;

    const response = await fetch(`${apiBaseUrl}/api/tts`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        text: text.value,
        voice: selectedVoice.value,
        max_new_tokens: requestMaxNewTokens,
        temperature: requestTemperature,
        top_p: requestTopP,
      }),
    });

    if (!response.ok) {
      let message = `TTS request failed with ${response.status}`;
      try {
        const payload = (await response.json()) as { detail?: unknown };
        if (payload.detail !== undefined) {
          message = formatApiErrorDetail(payload.detail);
        }
      } catch {
        // Leave the generic message in place.
      }
      throw new Error(message);
    }

    const blob = await response.blob();
    audioUrl.value = URL.createObjectURL(blob);
    const rateHeader = response.headers.get("x-sample-rate");
    const generationSecondsHeader = response.headers.get("x-generation-seconds");
    const realtimeFactorHeader = response.headers.get("x-realtime-factor");
    sampleRate.value = rateHeader ? Number(rateHeader) : null;
    generationSeconds.value = generationSecondsHeader ? Number(generationSecondsHeader) : null;
    realtimeFactor.value = realtimeFactorHeader ? Number(realtimeFactorHeader) : null;
    await fetchHistory();
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : "Unknown synthesis error";
  } finally {
    isLoading.value = false;
  }
}

onMounted(async () => {
  try {
    const storedTheme = window.localStorage.getItem(themeStorageKey);
    if (storedTheme === "light" || storedTheme === "dark") {
      applyTheme(storedTheme);
    } else {
      applyTheme(window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    }
    await fetchHealth();
    await fetchVoices();
    await fetchGenerationDefaults();
    await fetchHistory();
    if (!backendLoaded.value && backendState.value !== "error") {
      startHealthPolling();
    }
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : "Failed to load voices";
  }
});

watch(audioUrl, async (nextUrl) => {
  resetWaveform();
  if (!nextUrl) {
    return;
  }
  try {
    await inspectAudio(nextUrl);
  } catch (cause) {
    error.value = cause instanceof Error ? `Audio inspection failed: ${cause.message}` : "Audio inspection failed";
  }
});

onBeforeUnmount(() => {
  revokeAudioUrl();
  if (healthPollHandle !== null) {
    window.clearInterval(healthPollHandle);
  }
});
</script>

<template>
  <main class="page">
    <section class="panel">
      <div class="panel-header">
        <p class="eyebrow">hf-utils</p>
        <button type="button" class="theme-toggle" @click="toggleTheme">
          {{ themeLabel }} theme
        </button>
      </div>
      <h1>Orpheus TTS</h1>
      <p class="lede">
        FastAPI serves Orpheus inference. This Vite app sends text, receives a WAV response, and plays it back.
      </p>

      <div class="status">
        <strong>Backend:</strong>
        <span>{{ backendState }}</span>
        <span>device {{ backendDevice }}</span>
      </div>
      <p v-if="backendError" class="error">{{ backendError }}</p>

      <label class="field">
        <span>Voice</span>
        <select v-model="selectedVoice">
          <option v-for="voice in voices" :key="voice.id" :value="voice.id">
            {{ voice.label }}
          </option>
        </select>
      </label>

      <p class="meta">
        Available English voices: {{ voices.map((voice) => voice.label).join(", ") }}
      </p>

      <label class="field">
        <span>Text</span>
        <textarea v-model="text" rows="8" placeholder="Enter text to synthesize" />
      </label>

      <div class="control-grid">
        <label class="field">
          <span>Max New Tokens</span>
          <input v-model.number="maxNewTokens" type="number" min="32" max="4096" step="32" />
        </label>

        <label class="field">
          <span>Temperature</span>
          <input v-model.number="temperature" type="number" min="0" max="2" step="0.05" />
        </label>

        <label class="field">
          <span>Top P</span>
          <input v-model.number="topP" type="number" min="0.05" max="1" step="0.05" />
        </label>
      </div>

      <div class="actions">
        <button :disabled="!canSubmit" @click="submit">
          {{ isLoading ? "Generating..." : "Generate speech" }}
        </button>
        <a v-if="audioUrl" class="download" :href="audioUrl" download="orpheus-output.wav">Download WAV</a>
      </div>

      <p v-if="error" class="error">{{ error }}</p>
      <p v-else-if="sampleRate" class="meta">Sample rate: {{ sampleRate }} Hz</p>
      <p v-else-if="backendState !== 'ready'" class="meta">The model must finish loading before synthesis is available.</p>

      <audio v-if="audioUrl" class="player" :src="audioUrl" controls />

      <section v-if="waveformPath" class="waveform-panel">
        <div class="waveform-copy">
          <strong>Decoded WAV</strong>
          <span>{{ waveformFrames?.toLocaleString() }} frames</span>
          <span>{{ waveformDuration?.toFixed(2) }} s</span>
          <span v-if="generationSeconds !== null">generated in {{ generationSeconds.toFixed(2) }} s</span>
          <span v-if="realtimeFactor !== null">RTF {{ realtimeFactor.toFixed(2) }}x</span>
          <span>peak {{ waveformPeak?.toFixed(3) }}</span>
        </div>
        <svg class="waveform" viewBox="0 0 100 60" preserveAspectRatio="none" aria-label="Waveform preview">
          <line x1="0" y1="50" x2="100" y2="50" />
          <polyline :points="waveformPath" />
        </svg>
      </section>

      <section class="history" v-if="historyEntries.length > 0">
        <div class="history-header">
          <h2>Saved Runs</h2>
          <p class="meta">Prompts and WAV outputs are stored by the API and can be replayed later.</p>
        </div>

        <article v-for="entry in historyEntries" :key="entry.id" class="history-item">
          <div class="history-copy">
            <p class="history-text">{{ entry.text }}</p>
            <p class="history-meta">
              {{ entry.voice }} · {{ new Date(entry.created_at).toLocaleString() }} · {{ entry.sample_rate }} Hz
            </p>
            <p class="history-metrics">
              {{ entry.duration_seconds.toFixed(2) }} s audio · {{ entry.generation_seconds.toFixed(2) }} s generate ·
              RTF {{ entry.realtime_factor.toFixed(2) }}x
            </p>
          </div>
          <div class="history-actions">
            <button type="button" class="secondary-button" @click="openHistoryAudio(entry)">Replay</button>
            <a class="download" :href="`${apiBaseUrl}${entry.download_url}`" :download="`${entry.id}.wav`">Download</a>
          </div>
        </article>
      </section>
    </section>
  </main>
</template>
