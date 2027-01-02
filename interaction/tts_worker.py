"""Offline TTS process, executed with the selected model's Python environment."""
import argparse
import io
import json
from pathlib import Path
import struct
import sys
import wave


# IndexTTS2: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm.
VECTORS = {
    "neutral": [0, 0, 0, 0, 0, 0, 0, 0],
    "warm": [.55, 0, 0, 0, 0, 0, 0, .25],
    "supportive": [.12, 0, 0, 0, 0, .12, 0, .65],
    "calm": [0, 0, 0, 0, 0, 0, 0, .8],
    "reassuring": [.08, 0, 0, 0, 0, 0, 0, .9],
}


def load_indextts(model_dir, prompt):
    import numpy as np
    from indextts.infer_v2 import IndexTTS2

    cache = model_dir / "hf_cache"
    aux_paths = {
        "w2v_bert": str(cache / "w2v-bert-2.0"),
        "semantic_codec": str(cache / "semantic_codec_model.safetensors"),
        "campplus": str(cache / "campplus_cn_common.bin"),
        "bigvgan": str(cache / "bigvgan"),
    }
    model = IndexTTS2(cfg_path=str(model_dir / "config.yaml"), model_dir=str(model_dir),
                      use_qwen_emo=False, use_cuda_kernel=False, use_deepspeed=False, aux_paths=aux_paths)

    def render(text, tone, rate):
        hz, pcm = model.infer(spk_audio_prompt=str(prompt), text=text, output_path=None,
                              emo_vector=VECTORS[tone], use_random=False)
        samples = pcm.reshape(-1).astype(np.float32) / 32768
        if rate:
            import librosa
            samples = librosa.effects.time_stretch(samples, rate=1 + .04 * rate)
        return hz, samples

    render.device = str(model.device)
    return render


def encode_wav(hz, samples):
    import numpy as np
    from scipy.signal import resample_poly

    if not 8000 <= hz <= 96000 or samples.ndim != 1 or not 0 < samples.size <= hz * 90:
        raise ValueError("Invalid speech format")
    if not np.isfinite(samples).all() or not samples.any():
        raise ValueError("Invalid speech samples")
    if hz != 24000:
        samples = resample_poly(samples, 24000, hz)
    pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=("indextts2",))
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt", type=Path)
    args = parser.parse_args()
    if not args.source.is_dir() or not args.model.is_dir() or not args.prompt.is_file():
        raise FileNotFoundError("Missing offline speech resources")
    # Keep diagnostics from model libraries out of the binary response stream.
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    sys.path.insert(0, str(args.source))
    sys.path.insert(0, str(args.source / "third_party" / "Matcha-TTS"))
    render = load_indextts(args.model, args.prompt)
    device = render.device
    if device.startswith("cuda"):
        import torch

        device = f"GPU ({device} · {torch.cuda.get_device_name(device)})"
    elif device == "cpu":
        device = "CPU"
    output.write(f"READY {device}\n".encode("utf-8"))
    output.flush()
    for line in sys.stdin.buffer:
        request = json.loads(line)
        audio = encode_wav(*render(request["text"], request["tone"], request["rate"]))
        output.write(struct.pack(">I", len(audio)))
        output.write(audio)
        output.flush()


if __name__ == "__main__":
    main()
