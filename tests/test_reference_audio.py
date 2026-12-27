import ast
from pathlib import Path

import numpy as np
import soundfile as sf


def test_transcribe_stereo_wav(tmp_path):
    path = tmp_path / "reference.wav"
    sf.write(path, [[0.25, 0.75], [0.0, -0.5]], 24000)

    def pipeline(inputs, **kwargs):
        if isinstance(inputs, str):
            raise RuntimeError("Could not load libtorchcodec")  # noqa: TRY004
        assert inputs["sampling_rate"] == 24000
        assert inputs["raw"].dtype == np.float32
        np.testing.assert_array_equal(inputs["raw"], [0.5, -0.25])
        return {"text": " hello "}

    source = Path("src/f5_tts/infer/utils_infer.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "transcribe")
    namespace = {"asr_pipe": pipeline, "sf": sf}
    # Isolate transcription from model initialization and GPU dependencies.
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)  # noqa: S102
    assert namespace["transcribe"](str(path)) == "hello"
