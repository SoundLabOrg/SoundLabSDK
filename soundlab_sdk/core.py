"""Core signal-processing engine for Acoustic-RAG discrete harmonic tokenization."""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import torch  # type: ignore
    HAS_TORCH = True
except ImportError:  # pragma: no cover - torch optional
    torch = None
    HAS_TORCH = False


class AcousticRAGEngine:
    """
    Core signal processing and harmonic tokenization engine for Acoustic-RAG.
    Operates on a 40 kHz sampling grid with 2,000 uniform 10 Hz frequency partitions.
    Supports both PyTorch GPU tensor paths and high-performance NumPy CPU fallbacks.
    """

    def __init__(
        self,
        sample_rate: int = 40000,
        n_fft: int = 4000,
        hop_length: int = 800,
        num_bins: int = 2000,
        energy_floor_db: float = 10.0,
        db_offset: float = 120.0,
        cyclic_states: int = 1500,
        device: Optional[str] = None,
    ):
        self.sr = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.num_bins = num_bins
        self.energy_floor_db = energy_floor_db
        self.db_offset = db_offset
        self.cyclic_states = cyclic_states
        self.device = device or (
            "cuda" if HAS_TORCH and torch is not None and torch.cuda.is_available() else "cpu"
        )
        if HAS_TORCH:
            self.window = torch.hann_window(self.n_fft).to(self.device)
        else:
            self.window = np.hanning(self.n_fft)

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------
    def extract_tokens_numpy(self, waveform: np.ndarray) -> np.ndarray:
        """Pure NumPy implementation for environments without PyTorch."""
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=0)

        total_samples = len(waveform)
        frames = []
        # Coerce the window to a numpy array when running the NumPy path
        # (torch may have been imported, leaving self.window as a Tensor).
        window = self.window
        if hasattr(window, "cpu"):
            window = window.cpu().numpy()

        for start in range(0, total_samples - self.n_fft + 1, self.hop_length):
            segment = waveform[start : start + self.n_fft] * window
            fft_res = np.fft.rfft(segment, n=self.n_fft)
            mag = np.abs(fft_res[: self.num_bins])
            mag_db = 20.0 * np.log10(np.maximum(mag, 1e-6)) + self.db_offset
            tokens = np.where(
                mag_db < self.energy_floor_db, 0, np.round(mag_db)
            ).astype(np.int16)
            frames.append(tokens)

        if not frames:
            return np.zeros((0, self.num_bins), dtype=np.int16)
        return np.array(frames, dtype=np.int16)

    def extract_tokens(self, waveform) -> np.ndarray:
        """Transforms raw audio waveform into discrete INT16 token vectors."""
        if isinstance(waveform, np.ndarray) or not HAS_TORCH:
            if HAS_TORCH and torch is not None and isinstance(waveform, torch.Tensor):
                waveform = waveform.cpu().numpy()
            return self.extract_tokens_numpy(waveform)

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        waveform = waveform.to(self.device)

        stft = torch.stft(
            waveform.squeeze(0),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
        )

        stft_sliced = stft[0 : self.num_bins, :]
        mag = torch.abs(stft_sliced)
        mag_db = 20.0 * torch.log10(torch.clamp(mag, min=1e-6))
        db_energy = mag_db + self.db_offset

        tokens = torch.where(
            db_energy < self.energy_floor_db,
            torch.zeros_like(db_energy, dtype=torch.int16),
            torch.round(db_energy).to(torch.int16),
        )

        return tokens.t().cpu().numpy()

    # ------------------------------------------------------------------
    # Cyclic state aggregation
    # ------------------------------------------------------------------
    def aggregate_states(self, frames: np.ndarray) -> np.ndarray:
        """Map continuous time frames into `cyclic_states` invariant cyclic states."""
        num_frames = len(frames)
        settled_matrix = np.zeros(
            (self.cyclic_states, self.num_bins), dtype=np.int16
        )

        for s in range(self.cyclic_states):
            matching_indices = [i for i in range(num_frames) if i % self.cyclic_states == s]
            if matching_indices:
                matched_frames = frames[matching_indices]
                avg_bands = np.mean(matched_frames, axis=0)
                settled_int16 = np.where(
                    avg_bands < self.energy_floor_db, 0, np.round(avg_bands)
                ).astype(np.int16)
                settled_matrix[s] = settled_int16

        return settled_matrix
