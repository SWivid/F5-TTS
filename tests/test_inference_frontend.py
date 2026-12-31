import pytest
import torch

from f5_tts.infer.utils_infer import infer_batch_process
from f5_tts.model.utils import convert_char_to_pinyin


class RecordingSampler:
    def __init__(self):
        self.inputs = []

    def sample(self, *, text, duration, **kwargs):
        self.inputs.append(text)
        return torch.zeros((1, duration, 100)), None


class TestVocoder:
    def decode(self, mel):
        return torch.ones((1, mel.shape[-1] * 256))


def infer_chunks(sampler, chunks, **kwargs):
    audio = torch.ones((1, 2048)) * 0.1
    return infer_batch_process(
        (audio, 24000),
        "参考。",
        chunks,
        sampler,
        TestVocoder(),
        progress=None,
        cross_fade_duration=0,
        device="cpu",
        **kwargs,
    )


def test_default_tokenization():
    sampler = RecordingSampler()
    list(infer_chunks(sampler, ["銀行"]))
    assert sampler.inputs == [convert_char_to_pinyin(["参考。銀行"])]


@pytest.mark.parametrize("streaming", [False, True])
def test_custom_frontend_receives_reference_and_each_chunk(streaming):
    sampler = RecordingSampler()
    calls = []

    def frontend(reference, chunk):
        calls.append((reference, chunk))
        return (" ", chunk)

    output = list(infer_chunks(sampler, ["音樂", "參加"], text_frontend=frontend, streaming=streaming))
    assert output
    assert sorted(calls) == sorted([("参考。", "音樂"), ("参考。", "參加")])
    assert sorted(sampler.inputs) == sorted([[[" ", "音樂"]], [[" ", "參加"]]])
    # A later request with the same sampler resumes the stock path.
    list(infer_chunks(sampler, ["音樂"]))
    assert sampler.inputs[-1] == convert_char_to_pinyin(["参考。音樂"])


@pytest.mark.parametrize("bad", ["yin1 yue4", [], [" ", 1]])
def test_invalid_callback_output(bad):
    with pytest.raises(ValueError, match="non-empty sequence of token strings"):
        list(infer_chunks(RecordingSampler(), ["音樂"], text_frontend=lambda reference, chunk: bad))
