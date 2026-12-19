"""Sound Lab SDK — Discrete Harmonic Codebook Synthesis and Parametric Memory Grafting.

Version 0.1-beta. Successor to MusicAI (archived). Provides the acoustic-RAG
mathematical engine, SQLite codebook persistence, and parametric spectral
grafting post-processor in a pip-installable package.

Quickstart:

    import soundlab_sdk as sl

    engine = sl.Engine(sample_rate=40000, num_bins=2000)
    tokens = engine.extract_tokens(audio)
    settled = engine.aggregate_states(tokens)

Or via top-level convenience:

    tokens = sl.extract_tokens(audio)
"""

from .core import AcousticRAGEngine
from .codebook import CodebookStore
from .graft import AcousticRAGGrafter
from .harvester import CloudHarvester

__version__ = "0.1.0b0"
__all__ = ["AcousticRAGEngine", "CodebookStore", "AcousticRAGGrafter", "CloudHarvester", "__version__"]

# Convenience aliases
Engine = AcousticRAGEngine
Grafter = AcousticRAGGrafter


def extract_tokens(audio, sample_rate=40000, num_bins=2000, n_fft=4000, hop_length=800):
    """Extract discrete INT16 tokens from raw audio using default settings."""
    engine = AcousticRAGEngine(sample_rate=sample_rate, n_fft=n_fft,
                               hop_length=hop_length, num_bins=num_bins)
    return engine.extract_tokens(audio)
