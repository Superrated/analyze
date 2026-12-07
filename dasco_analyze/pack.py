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


def make_pack(song, out=None, model='htdemucs', device=None, stems_dir=None, max_seconds=None, progress=False,
              pack=True, card=True, full=False, style=None, on_stage=None):
    """Separates and analyses one song. Writes next to the song (or into the folder `out`):

        song.dasco.zip           the stem pack for the analyzer page          (pack=True)
        song.dasco-card.json     the Dasco card: tempo, key, patterns, blocks (card=True)
        song.analysis.json       every bar: patterns, chords, sections        (full=True)

    stems_dir: also write the four stems there as full-quality stereo WAV files.
    on_stage: called as on_stage(fraction, text) when a new step starts, for a progress bar.
    Returns {'pack': path or None, 'card': path or None, 'analysis': the full analysis or None}.
    """
    song = str(song)
    base = os.path.splitext(os.path.basename(song))[0]
    folder = str(out) if out else os.path.dirname(song)
    if folder:
        os.makedirs(folder, exist_ok=True)
    stage = on_stage or (lambda f, t: None)
    stage(0.02, 'Reading the song')
    x, sr = load_audio(song)
    if max_seconds:
        x = x[:, :int(max_seconds * sr)]
    stage(0.05, 'Splitting into drums, bass, vocals and other (the long part)')
    stems, ssr = separate(x, sr, model=model, device=device, progress=progress)
    res = {'pack': None, 'card': None, 'analysis': None}
    if stems_dir:
        os.makedirs(stems_dir, exist_ok=True)
        for k in STEMS:
            sf.write(os.path.join(stems_dir, f'{base}.{k}.wav'), stems[k].T, ssr, subtype='PCM_16')
    if pack:
        stage(0.8, 'Writing the stem pack')
        res['pack'] = write_pack(os.path.join(folder, base + '.dasco.zip'), x, sr, stems, ssr, os.path.basename(song), model)
    if card or full:
        from .analysis import analyze
        stage(0.85, 'Finding beats, chords and patterns')
        a = analyze(x, sr, stems, ssr, file=os.path.basename(song), style=style, model=model)
        res['analysis'] = a
        if card:
            res['card'] = os.path.join(folder, base + '.dasco-card.json')
            with open(res['card'], 'w', encoding='utf-8') as f:
                json.dump(a['card'], f, indent=1, ensure_ascii=False)
        if full:
            with open(os.path.join(folder, base + '.analysis.json'), 'w', encoding='utf-8') as f:
                json.dump(a, f, indent=1, ensure_ascii=False)
    return res
