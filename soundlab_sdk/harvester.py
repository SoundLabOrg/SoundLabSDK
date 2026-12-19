"""Autonomous cloud/crawler harness for populating Acoustic-RAG codebooks."""

from __future__ import annotations

from typing import Optional

try:
    import torch  # type: ignore
    import torchaudio  # type: ignore
    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional
    torch = None
    torchaudio = None
    HAS_TORCH = False

from .core import AcousticRAGEngine


class CloudHarvester:
    """Zero-cost cloud GPU crawler that streams audio, isolates stems, tokenizes,
    and persists discrete frames into an embedded SQLite codebook."""

    def __init__(
        self,
        sample_rate: int = 40000,
        n_fft: int = 4000,
        hop_length: int = 800,
        num_bins: int = 2000,
        device: Optional[str] = None,
    ):
        self.engine = AcousticRAGEngine(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            num_bins=num_bins,
            device=device,
        )

    def harvest_file(
        self,
        wav_path: str,
        db_path: str,
        category_id: int,
    ) -> int:
        """Tokenize a WAV file and persist its settled state matrix to `db_path`."""
        from .codebook import CodebookStore

        store = CodebookStore(db_path)

        from soundfile import read as sf_read  # lazy import

        audio, sr = sf_read(wav_path)
        if sr != self.engine.sr:
            raise ValueError(f"Expected {self.engine.sr} Hz, got {sr} Hz")

        tokens = self.engine.extract_tokens(audio)
        settled = self.engine.aggregate_states(tokens)
        store.insert_category_matrix(category_id, settled)
        return settled.shape[0]
