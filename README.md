# SoundLabSDK v0.1-beta

> **Discontinued predecessor**: MusicAI (Nexis4-Kpop/MusicAI) is archived in favor of this SDK.
> SoundLabSDK is maintained under **SoundLabOrg/SoundLabSDK**.

Sound Lab SDK — Discrete Harmonic Codebook Synthesis and Parametric Memory Grafting
for high-frequency continuous acoustic waveforms.

| Release | Status | License |
|---------|--------|---------|
| `v0.1-beta` | Released on `main` | MIT |

---

## What it does

SoundLabSDK bridges discrete semantic tokens and phase-settled high-frequency
spectral synthesis (12 kHz – 20 kHz) without multi-million parameter diffusion
post-processors. It implements:

1. **48 kHz Linear Nyquist Decomposition** — 2,000 uniform 10 Hz bins.
2. **Deterministic INT16 Decibel Clamping** — continuous spectrogram magnitudes
   into fast, indexable discrete tokens (4 KB per time frame).
3. **1,500-State Modulo Cyclic Harmonic Memory** (`S_1500`) — invariant cyclic
   state vectors preserving sub-genre timbral identity.
4. **Parametric Memory Grafting** — eliminates high-frequency metallic "husking"
   and restores organic phase coherence.
5. **Embedded SQLite codebook store** — `PRAGMA journal_mode = WAL`,
   `synchronous = OFF`.

---

## Integration with AudioLLM

SoundLabSDK shares the same 48 kHz math pipeline as AudioLLM:
- `n_fft=4000`, `hop_length=800`, `num_bins=2000`, `cyclic_states=1500`
- AudioLLM's four task models (T2M/TTS/STT/STS) use this backbone
- Our synthetic voice banks from this SDK supply 100% AI audio data
- AudioLLM model card at HF: https://huggingface.co/SoundLabSDK/AudioLLM

This SDK provides the codec/tokenization layer that AudioLLM's models
operate on — all work is 100% AI, no human donor audio.

---

## Quickstart

```bash
pip install soundlab-sdk==0.1.0b0
```

```python
import numpy as np
import soundlab_sdk as sl

# 1. Initialize engine (48 kHz, 2,000 linear bins)
engine = sl.Engine(sample_rate=48000, num_bins=2000)

# 2. Extract discrete tokens
audio = np.random.randn(48000).astype(np.float32)
tokens = engine.extract_tokens(audio)
print("Token shape:", tokens.shape)  # [frames, 2000]

# 3. Settle into 1,500 cyclic states
settled = engine.aggregate_states(tokens)
print("Settled matrix:", settled.shape)  # [1500, 2000]

# 4. Persist to embedded SQLite codebook
store = sl.CodebookStore("codebook.db")
store.insert_category_matrix(category_id=412, matrix_1500=settled)

# 5. Graft spectral harmonics to suppress husking
grafter = sl.Grafter(store)
refined = grafter.graft_spectral_harmonics(audio, category_id=412)
```

---

## Citation

```bibtex
@article{asghar2026acousticrag,
  title={Acoustic-RAG: Zero-Cost Discrete Harmonic Codebook Synthesis and Parametric Memory Grafting on Constrained Cloud Accelerators},
  author={Asghar, Raja Muhammad Ali},
  journal={arXiv preprint},
  year={2026},
  publisher={Zenodo},
  url={https://github.com/SoundLabOrg/SoundLabSDK}
}
```

---

## License

MIT License. Copyright (c) 2026 SoundLabOrg. See `LICENSE` for full terms.

---

## AudioLLM Integration

This SDK's math pipeline (`n_fft=4000`, `hop=800`, `num_bins=2000`, `cyclic_states=1500`)
is the same used by AudioLLM's four task models:
- Text→Music, Text→Speech, Speech→Text, Speech→Speech
- Full-scale trained on Kaggle T4 x2, 12 LibriVox files
- All safetensors, MIT-licensed

Model repo: https://huggingface.co/SoundLabSDK/AudioLLM
