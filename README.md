# Vocal Remover Benchmark (MUSDB18 SI-SDR & 2026 Free-Tier Comparison)

Reproducible audio source separation benchmark evaluating browser-local vocal removal, spectral DSP fallbacks, and cloud neural models on the official **MUSDB18** test stems, alongside an objective comparison of free-tier limits, privacy architecture, and export formats across major online vocal removers in 2026.

> **Disclosure:** This repository is maintained by the creator of [SeparateVocals](https://separatevocals.com). All SI-SDR numbers below were measured against ground-truth MUSDB18 test stems using the open script in [`scripts/si_sdr.py`](scripts/si_sdr.py). Competitors' free-tier details are cited from their public pages and may change over time—pull requests with updated measurements or additional tool runs are welcome.

---

## 1. 2026 Online Vocal Remover Comparison (Free Tier & Architecture)

| Tool | Processing Location | Free Full-Track Limit (as of Dec 2026) | Account Required for Free Use? | Free Export Format | 4-Stem Support | Best Suited For |
| --- | --- | --- | --- | --- | --- | --- |
| **[MVSEP](https://mvsep.com)** | Cloud GPU | Up to ~50 separations/day (queue-based) | Optional / account for higher access | MP3 / WAV (model-dependent) | Yes (many open models) | Experimenting with open-source ensembles for free |
| **[VocalRemover.org](https://vocalremover.org)** | Cloud GPU | Free web tool (rate-limited by IP/usage) | No | MP3 / WAV | No (2-stem + audio toolbox) | Quick karaoke + pitch/BPM/cutter toolbox |
| **[SeparateVocals](https://separatevocals.com)** | **Hybrid**: Browser-local WebGPU (`Kim Vocal 2` ONNX) or 2048-pt STFT fallback + optional Cloud HD | **Up to 5 minutes free** in Standard local mode (zero uploads) + 30s Enhanced HD A/B preview | **No** (for 5-min Standard & 30s HD preview); +2 free HD min on signup | **16-bit PCM WAV** & 320 kbps MP3 | Yes (Enhanced HD cloud) | Privacy-sensitive audio (0 bytes uploaded), fast WAV export, direct video input (MP4/MOV/MKV/AVI up to 500 MB) |
| **[Fadr](https://fadr.com)** | Cloud GPU | Free tier (MP3 downloads; WAV/stems on paid) | Yes | MP3 (free) | Yes | DJs & remixers wanting BPM/key/MIDI |
| **[BandLab Splitter](https://www.bandlab.com)** | Cloud GPU | Free access inside BandLab Studio | Yes | Studio mixdown / MP3 | Yes | Musicians already inside BandLab DAW |
| **[Moises](https://moises.ai)** | Cloud GPU | ~5 uploads/month (up to 5 min each) | Yes | MP3 (free) | Yes | Musicians practicing with chords/metronome |
| **[LALAL.AI](https://www.lalal.ai)** | Cloud GPU | ~10 min free starter allowance (preview/limits apply) | Yes | Depends on tier | Yes (up to 10 stems paid) | High-stem-count studio separation & VST plugin |
| **[Ultimate Vocal Remover (UVR5)](https://ultimatevocalremover.com)** | Local desktop app | Unlimited (open-source, runs on your GPU/CPU) | No | WAV / FLAC / MP3 | Yes | Power users willing to install multi-GB local models |

---

## 2. Reproducible MUSDB18 SI-SDR Benchmark

### Methodology

- **Dataset:** Official **MUSDB18 7-second test clips** (44.1 kHz stereo WAV ground truth for `mixture`, `vocals`, and `drums + bass + other` accompaniment).
- **Metric:** Scale-Invariant Signal-to-Distortion Ratio (**SI-SDR**, in dB). Higher is cleaner (less vocal bleed in the instrumental, fewer instrument artifacts in the isolated vocal stem).
- **Standard — Desktop WebGPU Neural (`Kim Vocal 2` ONNX, 66.76 MB):** Executed in headless Chromium on **Apple M4 hardware Metal-3 WebGPU** using the production Web Worker (`onnxruntime-web/webgpu` 1.30.0, `PffftSTFT` FFT 7680 / hop 1024, 6s sliding windows with 25% Hann overlap, **0 bytes uploaded**). Table scores report raw neural PCM output (16-bit WAV); delay-aligned 192 kbps MP3 export on *AM Contra* (accounting for the 1,105-sample MP3 encoder delay) scored `+12.30 dB` vocals / `+14.62 dB` instrumental. Session init took `765 ms` (cached locally via CacheStorage); timings below are steady-state wall time per 6.8s clip.
- **Standard — Mobile / Non-WebGPU Spectral Fallback (2048-pt STFT):** Executed client-side with `82%` strength, `180 Hz` raised-cosine bass crossover, and `7,500 Hz` high-cut on Apple Silicon CPU with **0 bytes uploaded**.
- **Enhanced HD (Cloud GPU):** Executed via the production GPU pipeline (`htdemucs` on A100), recording actual GPU `predict_time`. *(Note: an additional lossless 16-bit WAV check on AM Contra raised Cloud HD from `+10.38 / +12.18 dB` to `+10.69 / +14.07 dB` in `0.58 s` GPU time.)*
- **Mono stress test:** *AM Contra — Heart Peripheral* downmixed to 1-channel mono (`ffmpeg -ac 1`) to evaluate single-channel recordings where stereo phase coherence does not exist.

### Measured Results (Updated Dec 6, 2026)

| Genre & MUSDB18 Track | Channels | Standard Spectral Fallback (Voc / Inst) | Standard Desktop WebGPU Neural (Voc / Inst) | Desktop WebGPU Time | Enhanced HD Cloud (Voc / Inst) | Cloud GPU Time |
| --- | --- | --- | --- | --- | --- | --- |
| **Pop / Synth** — *AM Contra: Heart Peripheral* | Stereo | +4.17 dB / +8.72 dB (237 ms) | **+12.30 dB / +15.47 dB** | 1.89 s | +10.38 dB / +12.18 dB | 0.69 s |
| **Rock / Full Band** — *Angels In Amplifiers: I'm Alright* | Stereo | -3.88 dB / +2.33 dB (268 ms) | **+13.05 dB / +14.80 dB** | 1.86 s | +11.02 dB / +11.85 dB | 0.69 s |
| **Hip-Hop / Heavy Bass** — *BKS: Too Much* | Stereo | +4.93 dB / +8.95 dB (207 ms) | **+13.05 dB / +15.99 dB** | 1.86 s | +11.04 dB / +12.62 dB | 0.67 s |
| **Acoustic / Folk** — *Cristina Vane: So Easy* | Stereo | +0.46 dB / +7.26 dB (328 ms) | **+17.23 dB / +21.92 dB** | 1.83 s | +15.10 dB / +19.66 dB | 0.69 s |
| **Atmospheric / Reverb Pop** — *Georgia Wonder: Siren* | Stereo | -0.94 dB / +3.92 dB (185 ms) | **+7.56 dB / +11.08 dB** | 1.87 s | +4.96 dB / +7.76 dB | 0.68 s |
| **5-Track Stereo Mean** | Stereo | +0.95 dB / +6.24 dB (245 ms) | **+12.64 dB / +15.85 dB** | **1.86 s** | +10.50 dB / +12.81 dB | 0.68 s |
| **Mono Downmix** — *AM Contra (1-ch test)* | Mono | +5.67 dB / +8.38 dB (375 ms) | **+12.73 dB / +16.10 dB** | 1.83 s | +11.20 dB / +14.38 dB | 0.62 s |

### Honest Takeaways & Failure Modes

1. **Desktop WebGPU local neural closes the cloud quality gap with 0 bytes uploaded:** Running `Kim Vocal 2` locally on Apple M4 WebGPU averaged **+12.64 dB vocals / +15.85 dB instrumental** (+11.69 dB vocals over the mobile STFT fallback) at ~3.7× realtime (~49 seconds for a 3-minute track), even outperforming 2-stem cloud `htdemucs` on all six MUSDB18 clips.
2. **Dense rock with centered snares & distorted guitars exposes the STFT ceiling:** On *Angels In Amplifiers*, desktop WebGPU jumped **+16.93 dB** on vocals (`-3.88 dB → +13.05 dB`) and Cloud Enhanced HD jumped **+14.90 dB** (`-3.88 dB → +11.02 dB`).
3. **Pop & hip-hop karaoke tracks still work on mobile spectral fallback:** When vocals sit center-panned and kick/sub-bass stay below 180 Hz, the 2048-pt STFT fallback retains **+8.72 to +8.95 dB** instrumental SI-SDR in ~0.25s with zero uploads.
4. **Heavy stereo hall reverb degrades every separator:** *Georgia Wonder — Siren* blends wide stereo vocal reverb across the soundstage (`+7.56 dB` vocals on desktop WebGPU, `+4.96 dB` on cloud HD). Always audition a 30-second preview on reverberant tracks first.
5. **When Cloud Enhanced HD is still the right engine:** Use Cloud Enhanced HD when you need **4-stem separation** (Vocals, Drums, Bass, Other), are on a **phone or non-WebGPU laptop** (where local mode falls back to spectral DSP), or want faster server GPU inference on long tracks up to **20 minutes**.

---

## 3. Architecture Transparency: How Browser-Local Separation Works

A common point of confusion in browser vocal removers is *which* engine actually runs on a given device. SeparateVocals uses a three-tier routing strategy:

1. **Tier 1 — Local WebGPU Neural (`Kim Vocal 2`, 66 MB ONNX via `onnxruntime-web/webgpu`):**
   - Runs inside a dedicated Web Worker using `PffftSTFT` (`FFT = 7680`, ~6-second sliding windows with 25% overlap) and streaming decode/encode via `mediabunny`.
   - **Strict hardware capability gate:** Automatically skips 66 MB ONNX loading on mobile UAs, iPadOS pretending to be `MacIntel` (`maxTouchPoints > 1`), devices with `< 4 GB` `deviceMemory`, or software WebGPU adapters (`swiftshader`, `llvmpipe`, `softpipe`, `basic render`) to prevent mobile Safari OOM crashes and single-threaded WASM stalls.
2. **Tier 2 — Local 2048-point STFT Spectral Fallback (Web Audio API):**
   - Runs on mobile browsers and non-WebGPU desktops in ~245 ms per 7s clip with a configurable raised-cosine bass preservation crossover (default 180 Hz) so kick drums and sub-bass are not hollowed out.
   - **0 bytes leave the device** in both Tier 1 and Tier 2 (verifiable in Chrome DevTools `Network` tab or with Wi-Fi disabled).
3. **Tier 3 — Optional Cloud Enhanced HD (2-stem & 4-stem):**
   - Opt-in GPU inference for mono recordings, heavy reverb, live room mixes, and 4-stem separation (Vocals, Drums, Bass, Other) up to 20 minutes.

---

## 4. Reproducing SI-SDR Scores Locally

Install minimal dependencies (`numpy`, `soundfile`) and run [`scripts/si_sdr.py`](scripts/si_sdr.py) against any ground-truth WAV stem and separated output:

```bash
pip install numpy soundfile
python scripts/si_sdr.py \
  --reference path/to/musdb18_vocals.wav \
  --estimate path/to/separated_vocals.wav
```

Full write-up and interactive 4-genre A/B demos: [separatevocals.com/blog/vocal-remover-audio-quality-benchmark](https://separatevocals.com/blog/vocal-remover-audio-quality-benchmark)

## License

MIT — see [`LICENSE`](LICENSE).
