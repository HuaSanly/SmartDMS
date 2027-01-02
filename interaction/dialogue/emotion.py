"""Local, per-utterance vocal cues. Only the response style leaves this module."""

import numpy as np

from utils import get_logger, resolve_path

logger = get_logger(__name__)

_LABELS = {
    "HAPPY": "happy",
    "SAD": "sad",
    "ANGRY": "frustrated",
    "FEARFUL": "fearful",
}


def load_model(directory):
    root = resolve_path(directory)
    model, tokens = root / "model.int8.onnx", root / "tokens.txt"
    if not model.is_file() or not tokens.is_file():
        logger.info("未安装 SenseVoice，使用文字自述和驾驶员偏好")
        return None
    try:
        import sherpa_onnx

        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model), tokens=str(tokens), language="zh", num_threads=1, provider="cpu")
    except Exception:
        logger.warning("语音情绪模型不可用，继续普通对话")
        return None


def _speech_samples(blocks, rate):
    """Exclude silence and require enough voiced speech for a useful cue."""
    import webrtcvad

    samples = np.concatenate(blocks).astype(np.float32, copy=False)
    if samples.ndim != 1 or not np.isfinite(samples).all() or rate <= 0:
        return None
    if rate != 16000:
        from scipy.signal import resample_poly

        samples = resample_poly(samples, 16000, rate)
    pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2")
    detector = webrtcvad.Vad(2)
    voiced = [i for i in range(0, len(pcm) - 319, 320)
              if detector.is_speech(pcm[i:i + 320].tobytes(), 16000)]
    if len(voiced) < 30:
        return None
    return samples[voiced[0]:voiced[-1] + 320]


def infer_emotion(model, blocks, rate):
    """Ignore non-speech, unsupported labels and ambiguous results."""
    try:
        audio = _speech_samples(blocks, rate)
        if audio is None:
            return None
        stream = model.create_stream()
        stream.accept_waveform(16000, audio)
        model.decode_stream(stream)
        result = stream.result
        if result.event.strip("<|>").lower() != "speech":
            return None
        return _LABELS.get(result.emotion.strip("<|>").upper())
    except Exception:
        logger.warning("本轮语音情绪分析失败，继续普通对话")
        return None
