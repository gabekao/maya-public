from __future__ import annotations

from maya.config import Settings


def test_performed_voice_defaults_enable_one_canonical_recognizer() -> None:
    settings = Settings(_env_file=None)

    assert settings.voice_deepseek_speculation_enabled is False
    assert settings.voice_deepseek_speculative_tts_enabled is False
    assert settings.voice_transcript_refinement_enabled is False
    assert settings.voice_performed_utterance_enabled is True
    assert settings.voice_faster_whisper_enabled is True
    assert settings.voice_faster_whisper_embedded is True
    assert settings.voice_gemma_model == "google/gemma-4-12B-it-qat-q4_0-gguf"
