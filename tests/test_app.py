import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


def test_home_then_upload():
    app = AppTest.from_file(APP).run()
    assert not app.get("file_uploader")
    app.button[0].click().run()
    (uploader,) = app.get("file_uploader")
    assert {".wav", ".mp3", ".m4a", ".mp4", ".mov", ".webm"} <= set(uploader.proto.type)
    assert not app.exception
