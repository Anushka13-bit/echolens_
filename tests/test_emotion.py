from conftest import TONE

from pipeline.emotion import load, tag


def test_short_segments_are_skipped(make):
    wav = make("t.wav", *TONE, "-ar", "16000", "-ac", "1", "-t", "3")
    out = tag(wav, [{"start": 0, "end": 0.5}, {"start": 0.5, "end": 2.5}], load())
    assert out[0]["emotion"] is None
    assert out[1]["emotion"] in {"happy", "angry", "sad", "neutral"}


def test_all_weights_come_from_the_checkpoint():
    import torch
    from huggingface_hub import hf_hub_download

    from pipeline.emotion import MODEL

    saved = torch.load(hf_hub_download(MODEL, "pytorch_model.bin"), map_location="cpu",
                       weights_only=True)
    conv = load()[1].wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight
    prefix = "wav2vec2.encoder.pos_conv_embed.conv."
    assert torch.equal(conv.original0, saved[prefix + "weight_g"])
    assert torch.equal(conv.original1, saved[prefix + "weight_v"])
