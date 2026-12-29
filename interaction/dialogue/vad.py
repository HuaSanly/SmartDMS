"""Post-wake endpoint detection for the optional cloud-only transcription path."""
import numpy as np


class SpeechEndpoint:
    def __init__(self, cfg, rate):
        import webrtcvad

        self.detector = webrtcvad.Vad(2)
        self.rate = rate
        self.frame_size = rate // 50
        self.silence_frames = round(cfg.silence_sec * 50)
        self.max_frames = round(cfg.max_speech_sec * 50)
        self.wait_frames = round(cfg.speech_timeout_sec * 50)
        self.frames = self.voiced = self.quiet = 0
        self.remainder = np.empty(0, dtype=np.float32)

    def accept(self, block):
        data = np.concatenate((self.remainder, block))
        for offset in range(0, len(data) - self.frame_size + 1, self.frame_size):
            frame = data[offset:offset + self.frame_size]
            pcm = np.clip(frame * 32768, -32768, 32767).astype("<i2")
            self.frames += 1
            if self.detector.is_speech(pcm.tobytes(), self.rate):
                self.voiced += 1
                self.quiet = 0
            else:
                self.quiet += 1
            # Let the driver pause after the wake word before accepting an endpoint.
            if self.voiced >= 16 and (self.frames >= self.max_frames or
                                      (self.frames >= 80 and self.quiet >= self.silence_frames)):
                return "complete"
            if self.voiced < 16 and self.frames >= min(self.wait_frames, self.max_frames):
                return "timeout"
        self.remainder = data[len(data) // self.frame_size * self.frame_size:]
        return None
