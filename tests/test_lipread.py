import pytest
from conftest import VIDEO

from pipeline.lipread import load, read_lips


def test_rejects_long_clip(make):
    with pytest.raises(ValueError, match="30 seconds"):
        read_lips(make("long.mp4", *VIDEO, "-t", "31"), model=None)


def test_no_face(make):
    with pytest.raises(ValueError, match="No face"):
        read_lips(make("blank.mp4", *VIDEO, "-t", "2"), load())
