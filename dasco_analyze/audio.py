"""Reading audio files: soundfile first (WAV, FLAC, OGG, MP3), ffmpeg for everything else (M4A, AAC ...)."""
import shutil
import subprocess

import numpy as np
import soundfile as sf


def load_audio(path):
    """Returns (samples, rate). samples is float32, shape (channels, n), always 2 channels."""
    try:
        x, sr = sf.read(str(path), dtype='float32', always_2d=True)
        x = x.T
    except Exception:
        x, sr = _ffmpeg(path)
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    return np.ascontiguousarray(x[:2]), sr


def _ffmpeg(path, sr=44100):
    if not shutil.which('ffmpeg'):
        raise RuntimeError(f'Cannot read {path}: install ffmpeg to open this kind of file.')
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'f32le', '-ac', '2', '-ar', str(sr), '-']
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype='<f4').reshape(-1, 2).T.copy(), sr
