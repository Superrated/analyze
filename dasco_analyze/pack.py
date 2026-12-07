"""Stem packs: one .zip with the song and its four stems, read by the analyzer page (index.html).

    pack.json     what is inside
    mix.flac      the song, stereo, original rate
    drums.flac    bass.flac    vocals.flac    other.flac      the stems, mono, 22.05 kHz
"""
import io
import json
import os
import zipfile

import numpy as np
import soundfile as sf

from .audio import load_audio
from .stems import STEMS, separate

PACK_SR = 22050     # the analyzer page works at this rate


def _flac(x, sr):
    buf = io.BytesIO()
    sf.write(buf, np.clip(x.T, -1, 1), sr, format='FLAC', subtype='PCM_16')
    return buf.getvalue()


def _to_pack_rate(x, sr):
    import torch
    import julius
    if sr == PACK_SR:
        return x
    return julius.resample_frac(torch.from_numpy(np.ascontiguousarray(x)), sr, PACK_SR).numpy()


def write_pack(out, mix, sr, stems, stem_sr, file, model='htdemucs'):
    """Writes a stem pack from audio you already have. mix (2, n) at sr; stems {'drums': (2, m), ...} at stem_sr."""
    info = {'schema': 'dasco-pack@1', 'file': file, 'model': model, 'sampleRate': sr, 'stemRate': PACK_SR,
            'seconds': round(mix.shape[1] / sr, 2), 'stems': list(STEMS)}
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:       # FLAC is already compressed
        z.writestr('pack.json', json.dumps(info, indent=1))
        z.writestr('mix.flac', _flac(mix, sr))
        for k in STEMS:
            z.writestr(f'{k}.flac', _flac(_to_pack_rate(stems[k], stem_sr).mean(0, keepdims=True), PACK_SR))
    return out


def make_pack(song, out=None, model='htdemucs', device=None, stems_dir=None, max_seconds=None, progress=False):
    """Separates one song and writes its stem pack. Returns the path of the .zip.

    stems_dir: also write the four stems there as full-quality stereo WAV files.
    """
    song = str(song)
    base = os.path.splitext(os.path.basename(song))[0]
    out = str(out) if out else os.path.join(os.path.dirname(song), base + '.dasco.zip')
    x, sr = load_audio(song)
    if max_seconds:
        x = x[:, :int(max_seconds * sr)]
    stems, ssr = separate(x, sr, model=model, device=device, progress=progress)
    if stems_dir:
        os.makedirs(stems_dir, exist_ok=True)
        for k in STEMS:
            sf.write(os.path.join(stems_dir, f'{base}.{k}.wav'), stems[k].T, ssr, subtype='PCM_16')
    return write_pack(out, x, sr, stems, ssr, os.path.basename(song), model)
