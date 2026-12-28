"""The tutorial package runs, and its corpus needs both modalities."""

from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_spoken_claims_needs_text_and_audio(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(EXAMPLES)
    monkeypatch.chdir(tmp_path)
    from spoken_claims.run import compare

    scores = compare(tmp_path / "results", seeds=[0])
    fused = scores["text-audio"]["mean"]
    assert fused > 0.9
    assert fused > max(scores[m]["mean"] for m in ("text-only", "audio-only")) + 0.1
