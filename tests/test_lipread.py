import cv2
import pytest
from conftest import VIDEO

from pipeline.lipread import load, read_lips


def test_rejects_long_clip(make):
    with pytest.raises(ValueError, match="30 seconds"):
        read_lips(make("long.mp4", *VIDEO, "-t", "31"), model=None)


def test_no_face(make):
    with pytest.raises(ValueError, match="No face"):
        read_lips(make("blank.mp4", *VIDEO, "-t", "2"), load())


@pytest.mark.parametrize("size, expected", [("1920x1080", (854, 480)), ("321x321", (320, 320))])
def test_model_gets_a_small_even_sized_clip(make, size, expected):
    seen = []

    def model(clip):
        capture = cv2.VideoCapture(clip)
        seen.append((int(capture.get(3)), int(capture.get(4))))
        return "words"

    clip = make("big.webm", "-f", "lavfi", "-i", f"color=c=gray:s={size}:r=25", "-t", "0.2")
    assert read_lips(clip, model) == "words"
    assert seen == [expected]
