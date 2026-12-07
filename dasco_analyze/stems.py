"""Stem separation with Demucs (hybrid transformer): drums, bass, vocals, other."""
import numpy as np

STEMS = ('drums', 'bass', 'vocals', 'other')
_MODELS = {}


def pick_device(device=None):
    import torch
    if device and device != 'auto':
        return device
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def separate(x, sr, model='htdemucs', device=None, shifts=0, progress=False):
    """Splits a stereo song into stems.

    x: float32 array (2, n). Returns ({'drums': (2, m), 'bass': ..., 'vocals': ..., 'other': ...}, rate).
    The stems come back at the model's own rate (44.1 kHz).
    model: 'htdemucs' (fast) or 'htdemucs_ft' (four fine-tuned models, a little cleaner, four times slower).
    """
    import torch
    import julius
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = pick_device(device)
    if model not in _MODELS:
        m = get_model(model)
        m.eval()
        _MODELS[model] = m
    m = _MODELS[model]
    w = torch.from_numpy(np.ascontiguousarray(x))
    if sr != m.samplerate:
        w = julius.resample_frac(w, sr, m.samplerate)
    ref = w.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(m, ((w - mean) / std)[None], device=device, shifts=shifts, split=True, overlap=0.25, progress=progress)[0]
    out = (out * std + mean).cpu().numpy()
    return {name: out[i] for i, name in enumerate(m.sources) if name in STEMS}, m.samplerate
