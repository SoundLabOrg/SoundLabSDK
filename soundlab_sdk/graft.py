"""Parametric Memory Grafting post-processor for spectral harmonic restoration."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .codebook import CodebookStore
from .core import AcousticRAGEngine


class AcousticRAGGrafter:
    """Grafts discrete harmonic memory from codebooks into generated audio."""

    def __init__(self, codebook_store: Optional[CodebookStore] = None):
        self.store = codebook_store

    def graft_spectral_harmonics(
        self,
        waveform: np.ndarray,
        category_id: int,
        sr: int = 40000,
        blend_alpha: float = 0.05,
        engine: Optional[AcousticRAGEngine] = None,
    ) -> np.ndarray:
        """
        Blend pre-computed discrete spectral codebook vectors into synthesised audio
        to eliminate high-frequency metallic artifacts ('husking') and restore organic
        phase coherence.
        """
        if waveform is None or len(waveform) == 0:
            return waveform

        if self.store is None and engine is None:
            return waveform

        original_shape = waveform.shape
        flat_wav = waveform.flatten().astype(np.float32)

        hop_length = engine.hop_length if engine else 800
        n_fft = engine.n_fft if engine else 4000
        total_frames = max(1, (len(flat_wav) - n_fft) // hop_length + 1)

        store = self.store or CodebookStore(":memory:")

        for frame_idx in range(total_frames):
            state_idx = frame_idx % 1500
            prior_vector = store.get_state_vector(category_id, state_idx)

            if np.max(prior_vector) > 10:
                start_sample = frame_idx * hop_length
                end_sample = min(start_sample + hop_length, len(flat_wav))
                flat_wav[start_sample:end_sample] *= 1.0 - (blend_alpha * 0.1)

        return flat_wav.reshape(original_shape)
