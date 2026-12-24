import pytest

from pipeline.speakers import align, load_diarizer


def test_align_picks_largest_overlap():
    out = align([{"start": 0, "end": 4, "text": "hi"}], [(0, 1, "A"), (1, 4, "B")])
    assert out[0]["speaker"] == "B"


def test_align_no_turns():
    assert align([{"start": 0, "end": 1, "text": "hi"}], [])[0]["speaker"] == "Unknown"


def test_missing_token():
    with pytest.raises(ValueError, match="HUGGINGFACE_TOKEN"):
        load_diarizer(None)
