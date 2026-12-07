"""The analysis itself, on clean stems: tempo and beats, bars, key, chords, drum and bass patterns, song blocks.

    analyze(mix, sr, stems, stem_sr)  ->  {'card': {...}, 'bars': [...], 'patterns': {...}, 'chords': [...], 'sections': [...]}

The card has the same fields as the card of the analyzer page (schema dasco-card), so Dasco reads both.
Patterns are text, one character per 16th: drums use digits 1-9 for velocity and '.' for a rest;
bass uses 0 root, o octave, 3 third, 5 fifth, b seventh, L leading note, - hold (2 4 6 * = other tones).
"""
import warnings
from collections import Counter

import numpy as np
from scipy import signal

SR = 22050          # everything is analysed at this rate, mono
EH = 16             # envelope hop in samples
ER = SR / EH        # envelope rate (about 1378 per second)
STEMS = ('drums', 'bass', 'vocals', 'other')
NOTE = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
ROMAN = ['I', 'bII', 'II', 'bIII', 'III', 'IV', '#IV', 'V', 'bVI', 'VI', 'bVII', 'VII']
KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
BASS_MAP = {0: '0', 2: '2', 3: '3', 4: '3', 5: '4', 7: '5', 9: '6', 10: 'b', 11: 'b'}
LEGEND = ('patterns: 2 bars, one char per 16th · drums: digit = velocity · bass: 0 root, o octave, 3 third, 5 fifth, '
          'b seventh, L leading, - hold · conf 0–1')


def c2(v):
    return round(float(min(1.0, max(0.0, v))), 2)


def to_mono(x, sr):
    import librosa
    m = np.asarray(x, dtype=np.float32)
    if m.ndim == 2:
        m = m.mean(0)
    return m if sr == SR else librosa.resample(m, orig_sr=sr, target_sr=SR)


# ---------------------------------------------------------------- envelopes

def band_env(x, lo, hi):
    """Loudness envelope of one frequency band, at the envelope rate."""
    if lo and hi:
        sos = signal.butter(4, [lo, hi], 'bandpass', fs=SR, output='sos')
    elif hi:
        sos = signal.butter(4, hi, 'lowpass', fs=SR, output='sos')
    else:
        sos = signal.butter(4, lo, 'highpass', fs=SR, output='sos')
    y = signal.sosfiltfilt(sos, x)
    n = len(y) // EH
    e = np.sqrt((y[:n * EH].reshape(n, EH) ** 2).mean(1))
    w = signal.windows.hann(9)
    return np.convolve(e, w / w.sum(), mode='same')


def csum(e):
    return np.concatenate([[0.0], np.cumsum(e)])


def win_mean(cs, t0, t1):
    """Mean of an envelope between two times (seconds), from its cumulative sum."""
    a = int(np.clip(round(t0 * ER), 0, len(cs) - 1))
    b = int(np.clip(round(t1 * ER), a + 1, len(cs) - 1)) if a < len(cs) - 1 else a
    return (cs[b] - cs[a]) / max(1, b - a)


def rise(cs, t, after, before=0.04, gap=0.008, start=-0.004):
    """How much a band gets louder at time t: level just after minus level just before."""
    return max(0.0, win_mean(cs, t + start, t + after) - win_mean(cs, t - before - gap, t - gap))


# ---------------------------------------------------------------- beats and bars

def track_beats(drums, mix, kick_cs, hit_cs):
    """Beat times. Follows tempo drift, then puts the beats on the kick instead of on the offbeat."""
    import librosa
    src = drums if np.sqrt((drums ** 2).mean()) > 0.05 * np.sqrt((mix ** 2).mean()) else mix
    hop = 256
    oenv = librosa.onset.onset_strength(y=src, sr=SR, hop_length=hop)
    tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=oenv, sr=SR, hop_length=hop, start_bpm=120, std_bpm=0.6, max_tempo=180))[0])
    while tempo < 88:
        tempo *= 2
    while tempo > 176:
        tempo /= 2
    _, frames = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=hop, bpm=tempo, tightness=200, trim=False)
    beats = librosa.frames_to_time(frames, sr=SR, hop_length=hop)
    if len(beats) < 8:
        beats = np.arange(0, len(mix) / SR, 60 / tempo)
    # on the beat or between the beats? the kick decides
    ibi = float(np.median(np.diff(beats)))
    on = np.mean([rise(kick_cs, t - 0.02, 0.09) for t in beats])
    off = np.mean([rise(kick_cs, t - 0.02 + ibi / 2, 0.09) for t in beats])
    shifted = off > 1.25 * on
    if shifted:
        beats = beats + ibi / 2
    # fine alignment: slide every beat onto the drum attacks (same small shift for all)
    grid = np.arange(-0.06, 0.0601, 0.002)
    score = [np.mean([rise(hit_cs, t + d, 0.02, before=0.02, gap=0.004) for t in beats]) for d in grid]
    if max(score) > 0:
        # the attack is where the level rises fastest: take the earliest shift that reaches 70 % of the best
        best = max(score)
        d = next(g for g, s in zip(grid, score) if s >= 0.7 * best)
        beats = beats + d
    beats = beats[(beats >= -0.03) & (beats < len(mix) / SR)]
    beats = np.maximum(beats, 0)
    ibis = np.diff(beats)
    bpm = 60 / float(np.median(ibis))
    stability = c2(1 - 4 * float(np.std(ibis)) / float(np.mean(ibis)))
    clear = c2((max(on, off) - min(on, off)) / (max(on, off) + 1e-9))
    return beats, bpm, stability, clear


def beat_chroma(y, beats):
    import librosa
    hop = 512
    C = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=hop, fmin=librosa.note_to_hz('C1'), n_octaves=6)
    fr = np.clip(librosa.time_to_frames(beats, sr=SR, hop_length=hop), 0, C.shape[1] - 1)
    out = np.zeros((len(beats), 12))
    for i in range(len(beats)):
        a, b = fr[i], fr[i + 1] if i + 1 < len(beats) else C.shape[1]
        out[i] = C[:, a:max(a + 1, b)].mean(1)
    return out


def find_downbeat(beats, snare_cs, chroma_b, level_b):
    """Which beat is beat 1 of the bar (0-3): backbeat on 2 and 4, chords and parts change on 1."""
    n = len(beats)
    sn = np.array([rise(snare_cs, t, 0.085, start=0.018) for t in beats])
    nov = np.zeros(n)
    for i in range(2, n - 1):
        a, b = chroma_b[i - 2:i].mean(0), chroma_b[i:i + 2].mean(0)
        na, nb_ = np.linalg.norm(a), np.linalg.norm(b)
        nov[i] = 1 - float(a @ b) / (na * nb_) if na > 1e-9 and nb_ > 1e-9 else 0
    ch = np.zeros(n)
    for i in range(4, n - 4):
        ch[i] = np.abs(level_b[i:i + 4].mean(0) - level_b[i - 4:i].mean(0)).sum()

    def peaks(v, w):                              # keep only the local maxima: a change belongs to one beat
        return np.array([x if x > 0 and x >= v[max(0, i - w):i + w + 1].max() else 0.0 for i, x in enumerate(v)])
    nov, ch = peaks(nov, 2), peaks(ch, 3)

    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9) if v.std() > 1e-9 else np.zeros_like(v)
    back = np.array([sn[(p + 1) % 4::4].mean() + sn[(p + 3) % 4::4].mean() - sn[p % 4::4].mean() - sn[(p + 2) % 4::4].mean() for p in range(4)])
    harm = np.array([nov[p::4].mean() for p in range(4)])
    part = np.array([ch[p::4].mean() for p in range(4)])
    score = 0.7 * z(back) + z(harm) + z(part)
    order = np.argsort(-score)
    return int(order[0]), c2((score[order[0]] - score[order[1]]) / 2)


def make_bars(beats, phase):
    """Bars as lists of 17 step times (16 steps plus the end)."""
    bars = []
    ibi = float(np.median(np.diff(beats)))
    for i in range(phase, len(beats) - 3, 4):
        b = list(beats[i:i + 5])
        if len(b) < 5:
            b.append(b[-1] + ibi)
        steps = [b[q] + (b[q + 1] - b[q]) * k / 4 for q in range(4) for k in range(4)] + [b[4]]
        bars.append(np.array(steps))
    return bars


# ---------------------------------------------------------------- patterns

def step_values(bars, cs, after, start=-0.004):
    return np.array([[rise(cs, t, after, start=start) for t in b[:16]] for b in bars])


def step_peaks(bars, e, cs):
    """For short sounds (hats): the peak right at the step, above the level just before it."""
    def one(t):
        a = max(0, int((t - 0.006) * ER))
        seg = e[a:a + int(0.03 * ER)]
        return max(0.0, float(seg.max()) - win_mean(cs, t - 0.03, t - 0.008)) if len(seg) else 0.0
    return np.array([[one(t) for t in b[:16]] for b in bars])


def to_strings(V, thr):
    """Step values to pattern text. The level of a normal hit is the 95th percentile of all steps."""
    ref = float(np.percentile(V, 95)) if V.size else 0
    if ref <= 1e-7:
        return ['' for _ in V], np.zeros_like(V, dtype=bool), ref
    H = V > thr * ref
    out = []
    for row, hits in zip(V, H):
        out.append(''.join(str(int(np.clip(round(9 * v / ref), 1, 9))) if h else '.' for v, h in zip(row, hits)) if hits.any() else '')
    return out, H, ref


def drum_patterns(bars, env):
    cs = {k: csum(v) for k, v in env.items()}
    out = {}
    KV, SV = step_values(bars, cs['kick'], 0.05), step_values(bars, cs['snare'], 0.085, start=0.018)   # snare: after the click
    kick, KH, kref = to_strings(KV, 0.3)
    # a kick also clicks in the snare band. Kicks without a snare show how much: take that share off every kick step
    if KH.any():
        ratio = SV[KH] / (KV[KH] + 1e-12)
        lo, hi = float(np.percentile(ratio, 20)), float(np.percentile(ratio, 85))
        alone = SV[~KH]
        elsewhere = len(alone) and float(np.percentile(SV, 95)) > 0 and (alone > 0.4 * float(np.percentile(SV, 95))).mean() > 0.02
        if hi > 1.8 * lo or elsewhere:              # some kick steps are louder there than others: those have the snare
            SV = np.where(KH, np.maximum(0, SV - 1.6 * lo * KV), SV)
        else:                                       # every kick step looks the same and nothing else hits: it is the kick itself
            SV = np.where(KH, 0, SV)
    snare, SH, _ = to_strings(SV, 0.4)
    HV = step_peaks(bars, env['hat'], cs['hat'])
    # a snare is also loud in the hat band: on snare steps, take the hat from the same spot one beat before and after
    raw = HV.copy()
    for b in range(len(bars)):
        for s in range(16):
            if SH[b][s]:
                near = [raw[b][o] for o in ((s + 4) % 16, (s - 4) % 16) if not SH[b][o]]
                HV[b][s] = float(np.mean(near)) if near else 0
    _, HH, href = to_strings(HV, 0.25)
    chat, ohat = [], []
    for b, bar in enumerate(bars):
        c, o = ['.'] * 16, ['.'] * 16
        is_open = [False] * 16
        for s in range(16):
            if not HH[b][s]:
                continue
            t, step = bar[s], bar[s + 1] - bar[s]
            ring = win_mean(cs['hat'], t + 0.55 * step, t + 0.9 * step) / (win_mean(cs['hat'], t, t + 0.03) + 1e-9)
            is_open[s] = ring > 0.12
        for s in range(16):
            if not HH[b][s]:
                continue
            if SH[b][s]:                            # the snare rings in the hat band too: open or closed as on the beats around it
                near = [is_open[o] for o in ((s + 4) % 16, (s - 4) % 16) if not SH[b][o] and HH[b][o]]
                is_open[s] = bool(near) and all(near)
            (o if is_open[s] else c)[s] = HV[b][s]
        chat.append(c)
        ohat.append(o)
    for rows in (chat, ohat):                       # velocity against the normal hit of its own kind
        vals = [v for r in rows for v in r if v != '.']
        ref = float(np.percentile(vals, 90)) if vals else 1
        for i, r in enumerate(rows):
            rows[i] = ''.join('.' if v == '.' else str(int(np.clip(round(9 * v / ref), 1, 9))) for v in r) if any(v != '.' for v in r) else ''
    out.update(kick=kick, snare=snare, chat=chat, ohat=ohat)
    # kick decay: time to fall to a tenth of the peak
    dec = []
    e = env['kick']
    for b, bar in enumerate(bars):
        for s in range(16):
            if KH[b][s]:
                a = int(bar[s] * ER)
                seg = e[a:a + int(0.7 * ER)]
                if len(seg) > 10:
                    p = int(np.argmax(seg[:int(0.06 * ER)]))
                    below = np.nonzero(seg[p:] < 0.1 * seg[p])[0]
                    if len(below):
                        dec.append(below[0] / ER * 1000)
    return out, (round(float(np.median(dec))) if dec else None)


def main2(bars, exact=False):
    """Most common 2-bar pattern and how consistently the song sticks to it (within 2 steps)."""
    E = '.' * 16
    f, first, all_, n = Counter(), {}, {}, 0
    for b in range(0, len(bars) - 1, 2):
        if not bars[b] and not bars[b + 1]:
            continue
        n += 1
        s = (bars[b] or E) + (bars[b + 1] or E)
        k = s if exact else ''.join('x' if c in '123456789' else c for c in s)
        f[k] += 1
        first.setdefault(k, s)
        all_.setdefault(k, []).append(s)
    if not n:
        return None
    best = f.most_common(1)[0][0]
    dig = lambda c: c not in '.-'
    near = sum(c for k, c in f.items() if sum(dig(k[i]) != dig(best[i]) for i in range(32)) <= 2)
    pat = first[best]
    if not exact:                                   # velocities: the usual one per step, not those of the first time it is played
        same = [s for s in all_[best]]
        pat = ''.join(str(int(np.median([int(s[i]) for s in same]))) if best[i] == 'x' else '.' for i in range(32))
    return {'pat': pat, 'conf': c2(near / n), 'bars': n * 2}


def bass_notes(bass, bars):
    """Bass notes per bar: [step, midi, length in steps]."""
    import librosa
    sr4 = SR // 4
    y = librosa.resample(bass, orig_sr=SR, target_sr=sr4)
    hop = 32                                        # short frames: a 16th at 130 BPM is only 115 ms
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        f0, voiced, _ = librosa.pyin(y, fmin=30.0, fmax=330.0, sr=sr4, frame_length=512, hop_length=hop)
    midi = np.where(voiced & np.isfinite(f0), 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440), np.nan)
    ft = hop / sr4
    env = band_env(bass, 30, 500)
    cs = csum(env)
    V = step_values(bars, cs, 0.05)
    ref = float(np.percentile(V, 95)) if V.size else 0
    lvl = float(np.percentile(env, 95))
    notes = [[] for _ in bars]
    if ref <= 1e-7 or lvl <= 1e-7:
        return notes

    def pitch(t0, t1):
        a, b = int(t0 / ft), max(int(t0 / ft) + 1, int(t1 / ft))
        m = midi[a:b]
        m = m[np.isfinite(m)]
        return int(round(float(np.median(m)))) if len(m) else None
    cur, prev = None, None
    for b, bar in enumerate(bars):
        for s in range(16):
            t, step = bar[s], bar[s + 1] - bar[s]
            sounding = win_mean(cs, t + 0.2 * step, t + 0.8 * step) > 0.15 * lvl
            p = pitch(t + 0.4 * step, t + 0.95 * step) if sounding else None
            new = V[b][s] > 0.25 * ref or (sounding and cur is not None and p is not None and prev is not None and abs(p - prev) >= 1)
            if sounding and (new or cur is None) and p is not None:
                cur = [s, p, 1]
                notes[b].append(cur)
                prev = p
            elif sounding and cur is not None and notes[b] and notes[b][-1] is cur:
                cur[2] += 1
            else:
                cur = None
    # octave check against the sound itself: a note one octave too low has nothing on its odd harmonics
    N = 8192

    def parts(seg, f):
        w = seg * np.hanning(len(seg))
        mag = np.abs(np.fft.rfft(w, N))
        at = lambda fr: float(mag[max(1, int(round(fr * N / SR)) - 1): int(round(fr * N / SR)) + 2].max()) if fr < SR / 2 - 50 else 0.0
        return sum(at(f * h) for h in (1, 3, 5)), sum(at(f * h) for h in (2, 4, 6))
    for b, bar in enumerate(bars):
        for nt in notes[b]:
            s, m, ln = nt
            step = bar[s + 1] - bar[s]
            a0, a1 = int((bar[s] + 0.25 * step) * SR), int((bar[s] + min(ln, 2) * step * 0.95) * SR)
            seg = bass[a0:a1]
            if len(seg) < 0.05 * SR:
                continue
            for _ in range(2):
                f = 440 * 2 ** ((m - 69) / 12)
                odd, even = parts(seg, f)
                if odd < 0.12 * (odd + even) and m + 12 <= 72:
                    m += 12
                else:
                    break
            nt[1] = m
    return notes


def bass_strings(notes, roots):
    """Notes to Dasco letters, relative to the chord root of each bar."""
    nB = len(notes)
    low = [np.inf] * nB
    for b in range(nB):
        for s, m, ln in notes[b]:
            if roots[b] is not None and (m - roots[b]) % 12 == 0:
                for k in range(max(0, b - 2), min(nB, b + 3)):
                    low[k] = min(low[k], m)
    out = []
    for b in range(nB):
        if not notes[b]:
            out.append('')
            continue
        row = ['.'] * 16
        nxt = roots[b + 1] if b + 1 < nB and roots[b + 1] is not None and roots[b + 1] != roots[b] else None
        for s, m, ln in notes[b]:
            iv = (m - roots[b]) % 12 if roots[b] is not None else None
            if iv is None:
                ch = '*'
            elif iv == 0:
                ch = 'o' if m >= low[b] + 12 else '0'
            elif nxt is not None and s >= 8 and (nxt - m) % 12 == 1 and iv not in (3, 4, 7):
                ch = 'L'
            else:
                ch = BASS_MAP.get(iv, '*')
            row[s] = ch
            for j in range(1, ln):
                if s + j < 16 and row[s + j] == '.':
                    row[s + j] = '-'
        out.append(''.join(row))
    return out


# ---------------------------------------------------------------- harmony

def detect_key(g):
    cands = []
    for r in range(12):
        v = np.roll(g, -r)
        cands.append((float(np.corrcoef(v, KS_MAJ)[0, 1]), r, 'major'))
        cands.append((float(np.corrcoef(v, KS_MIN)[0, 1]), r, 'minor'))
    cands.sort(reverse=True)
    return cands


def bar_chords(chroma_bar, bass_chroma, strong, key):
    """One chord per bar: triad templates on the harmony stems, the bass points at the root."""
    tonic, mode = key
    dia = {(tonic + d) % 12: q for d, q in zip([0, 2, 4, 5, 7, 9, 11] if mode == 'major' else [0, 2, 3, 5, 7, 8, 10],
                                                ['', 'm', 'm', '', '', 'm', 'm'] if mode == 'major' else ['m', 'm', '', 'm', 'm', '', ''])}
    out = []
    for c, bc, ok in zip(chroma_bar, bass_chroma, strong):
        bn = bc / (bc.sum() + 1e-9)
        if not ok:
            if bc.sum() <= 1e-9:
                out.append(None)
                continue
            r = int(np.argmax(bn))
            out.append((r, dia.get(r, ''), False))
            continue
        cn = c / (np.linalg.norm(c) + 1e-9)
        best = None
        for r in range(12):
            for q, iv in (('', (0, 4, 7)), ('m', (0, 3, 7))):
                s = sum(cn[(r + i) % 12] for i in iv) / np.sqrt(3) + 0.5 * bn[r]
                if best is None or s > best[0]:
                    best = (s, r, q)
        _, r, q = best
        tri = np.mean([cn[(r + i) % 12] for i in ((0, 4, 7) if q == '' else (0, 3, 7))])
        b7, M7 = cn[(r + 10) % 12], cn[(r + 11) % 12]
        sev = max(b7, M7) > 0.6 * tri
        if sev:
            q = (q + '7') if b7 >= M7 else ('maj7' if q == '' else 'm7')
        out.append((r, q, sev))
    return out


def chord_name(c):
    return '–' if c is None else NOTE[c[0]] + c[1]


def roman(c, tonic):
    if c is None:
        return '–'
    r, q = c[0], c[1]
    num = ROMAN[(r - tonic) % 12]
    if q.startswith('m') and not q.startswith('maj'):
        num = num.lower().replace('b', 'b')
    return num + ('7' if '7' in q else '')


def chord_loop(chords):
    names = [chord_name(c) for c in chords]
    idx = [i for i, c in enumerate(chords) if c is not None]
    if len(idx) < 4:
        return None
    a, b = idx[0], idx[-1] + 1
    seq = names[a:b]
    P = {}
    for L in (1, 2, 4, 8, 16):
        pairs = [(seq[i], seq[i + L]) for i in range(len(seq) - L) if seq[i] != '–' and seq[i + L] != '–']
        if len(pairs) >= max(2, L):
            P[L] = sum(x == y for x, y in pairs) / len(pairs)
    if not P or max(P.values()) < 0.4:
        return None
    L = min(k for k, v in P.items() if v >= 0.85 * max(P.values()))
    wins = Counter(tuple(seq[i:i + L]) for i in range(0, len(seq) - L + 1, L) if '–' not in seq[i:i + L])
    if not wins:
        return None
    best, count = wins.most_common(1)[0]
    i0 = next(i for i in range(0, len(seq) - L + 1, L) if tuple(seq[i:i + L]) == best)
    return {'bars': L, 'names': list(best), 'count': count, 'at': a + i0, 'conf': c2(P[L])}


# ---------------------------------------------------------------- song blocks

def song_blocks(level_bar):
    """Which parts play in which bars, cut into blocks. level_bar: {stem: loudness per bar}."""
    nB = len(next(iter(level_bar.values())))
    tot = {k: float((v ** 2).sum()) for k, v in level_bar.items()}
    alltot = sum(tot.values()) + 1e-12
    act = {}
    for k, v in level_bar.items():
        ref = float(np.percentile(v, 90)) if nB else 0
        act[k] = (v > 0.25 * ref) if tot[k] / alltot > 0.01 and ref > 0 else np.zeros(nB, dtype=bool)
    PART = {'drums': 'drums', 'bass': 'bass', 'other': 'chords', 'vocals': 'vocals'}
    sets = [tuple(PART[k] for k in ('drums', 'bass', 'other', 'vocals') if act[k][b]) for b in range(nB)]
    # single odd bars follow their neighbours
    for b in range(1, nB - 1):
        if sets[b] != sets[b - 1] and sets[b] != sets[b + 1] and sets[b - 1] == sets[b + 1]:
            sets[b] = sets[b - 1]
    blocks = []
    for b, s in enumerate(sets):
        if blocks and blocks[-1]['parts'] == list(s):
            blocks[-1]['bars'] += 1
        else:
            blocks.append({'start': b, 'bars': 1, 'parts': list(s)})
    i = 1
    while i < len(blocks):                       # a 1-bar block joins the block before it
        if blocks[i]['bars'] < 2:
            blocks[i - 1]['bars'] += blocks[i]['bars']
            del blocks[i]
        else:
            i += 1
    i = 1
    while i < len(blocks):
        if blocks[i]['parts'] == blocks[i - 1]['parts']:
            blocks[i - 1]['bars'] += blocks[i]['bars']
            del blocks[i]
        else:
            i += 1
    full = max((len(b['parts']) for b in blocks), default=0)
    for i, b in enumerate(blocks):
        p = b['parts']
        if not p:
            b['n'] = 'silence'
        elif i == 0 and len(p) < full:
            b['n'] = 'intro'
        elif i == len(blocks) - 1 and len(p) < full:
            b['n'] = 'outro'
        elif 'drums' not in p:
            b['n'] = 'breakdown'
        elif len(p) == full:
            b['n'] = 'main'
        else:
            b['n'] = 'verse'
    entry, seen = [], set()
    for s in sets:
        for p in s:
            if p not in seen:
                seen.add(p)
                entry.append(p)
    lens = [b['bars'] for b in blocks if b['bars'] >= 4]
    phrase = 8 if lens and sum(x % 8 == 0 for x in lens) / len(lens) >= 0.6 else 4
    fit = sum(x % 4 == 0 for x in [b['bars'] for b in blocks]) / max(1, len(blocks))
    return blocks, entry, phrase, c2(fit)


def swing16(bars, hat_env, H):
    """Where the off 16ths sit between two 8ths, in percent (50 = straight, 66 = triplet swing)."""
    pos = []
    for b, bar in enumerate(bars):
        for s in range(1, 16, 2):
            if not H[b][s]:
                continue
            step = bar[s + 1] - bar[s]
            a, e = int((bar[s] - 0.45 * step) * ER), int((bar[s] + 0.45 * step) * ER)
            seg = np.diff(hat_env[max(0, a):e])
            if len(seg) > 4:
                t = (max(0, a) + int(np.argmax(seg))) / ER
                pos.append((t - bar[s - 1]) / (bar[s + 1] - bar[s - 1]))
    return (int(round(100 * float(np.median(pos)))), len(pos)) if len(pos) >= 8 else (50, len(pos))


# ---------------------------------------------------------------- everything together

def analyze(mix, sr, stems, stem_sr, file='track', style=None, model=None):
    """mix (2, n) or (n,) at sr; stems {'drums', 'bass', 'vocals', 'other'} at stem_sr. Returns the full analysis."""
    m = to_mono(mix, sr)
    S = {k: to_mono(stems[k], stem_sr) for k in STEMS}
    n = min([len(m)] + [len(v) for v in S.values()])
    m, S = m[:n], {k: v[:n] for k, v in S.items()}
    W = []

    env = {'kick': band_env(S['drums'], 30, 130), 'snare': band_env(S['drums'], 1000, 4000), 'hat': band_env(S['drums'], 7000, None)}
    kick_cs, snare_cs = csum(env['kick']), csum(env['snare'])
    beats, bpm, stability, clear = track_beats(S['drums'], m, kick_cs, csum(band_env(S['drums'], 30, 10000)))
    tempo = {'bpm': round(bpm, 1), 'conf': c2(0.5 * stability + 0.5 * clear)}
    if bpm < 100 or bpm > 136:
        tempo['alt'] = round(bpm * 2 if bpm < 100 else bpm / 2, 1)
        W.append(f'Tempo {round(bpm)} is unusual for disco/house – it may really be {round(tempo["alt"])} BPM.')

    harm = S['other'] + S['bass'] + S['vocals']
    chroma_b = beat_chroma(harm, beats)
    full_env = {k: band_env(S[k], 30, 10000) for k in STEMS}
    full_cs = {k: csum(v) for k, v in full_env.items()}
    ends = list(beats[1:]) + [n / SR]
    floor = 0.01 * max(float(np.percentile(v, 95)) for v in full_env.values()) + 1e-9
    level_b = np.array([[20 * np.log10(win_mean(full_cs[k], a, b) + floor) for k in STEMS] for a, b in zip(beats, ends)])
    phase, phase_conf = find_downbeat(beats, snare_cs, chroma_b, level_b)
    bars = make_bars(beats, phase)
    nB = len(bars)
    if nB < 4:
        raise ValueError('Track too short – need at least 4 bars.')

    # drums
    pat, kick_ms = drum_patterns(bars, env)
    drums = {'kit': None if kick_ms is None else '808' if kick_ms > 450 else '909' if kick_ms > 250 else 'live', 'kickDecayMs': kick_ms}
    dc = []
    for k in ('kick', 'snare', 'chat', 'ohat'):
        mm = main2(pat[k])
        if not mm or mm['bars'] < nB * 0.15:
            continue
        drums[k] = {'p': mm['pat'], 'conf': mm['conf'], 'on': c2(mm['bars'] / nB)}
        if k in ('kick', 'snare', 'chat'):
            dc.append(mm['conf'])
    drums['conf'] = c2(sum(dc) / len(dc) if dc else 0)
    if 'kick' not in drums:
        W.append('No steady kick pattern found – drum data is unreliable for this track.')

    # harmony
    notes = bass_notes(S['bass'], bars)
    bar_of = lambda X: np.array([X[phase + 4 * b: phase + 4 * b + 4].mean(0) for b in range(nB)])
    chroma_bar = bar_of(chroma_b)
    bass_chroma = np.zeros((nB, 12))
    for b in range(nB):
        for s, mi, ln in notes[b]:
            bass_chroma[b][mi % 12] += ln * (2 if s == 0 else 1)
    other_lvl = np.array([win_mean(full_cs['other'], bar[0], bar[16]) for bar in bars])
    strong = other_lvl > 0.2 * (np.percentile(other_lvl, 90) + 1e-9)
    if float((S['other'] ** 2).sum()) < 0.01 * float((m ** 2).sum()):
        strong[:] = False
    g = chroma_bar[strong].sum(0) + 0.5 * bass_chroma.sum(0) / (bass_chroma.sum() + 1e-9) * (chroma_bar[strong].sum() + 1e-9) if strong.any() else bass_chroma.sum(0)
    cands = detect_key(g)
    chords = bar_chords(chroma_bar, bass_chroma, strong, (cands[0][1], cands[0][2]))
    loop = chord_loop(chords)
    # the key and its relative look alike in the note count: the chords break the tie
    names = [chord_name(c) for c in chords if c is not None]
    share = Counter(names)

    def tonic_bonus(r, mode):
        nm = NOTE[r] + ('m' if mode == 'minor' else '')
        hit = sum(v for k, v in share.items() if k == nm or k.startswith(nm + '7') or k == nm + 'aj7' or (mode == 'major' and k == NOTE[r] + 'maj7'))
        first = loop is not None and (loop['names'][0] == nm or loop['names'][0].rstrip('7') == nm)
        return 0.15 * hit / max(1, len(names)) + (0.1 if first else 0)
    scored = sorted(((r_ + tonic_bonus(t, md), t, md) for r_, t, md in cands if r_ > cands[0][0] - 0.15), reverse=True)
    kr, tonic, mode = scored[0]
    second = scored[1][0] if len(scored) > 1 else cands[1][0]
    scale = mode
    if mode == 'minor' and g[(tonic + 9) % 12] > 1.15 * g[(tonic + 8) % 12] and g[(tonic + 9) % 12] > 0.4 * g.max():
        scale = 'dorian'
    if mode == 'major' and g[(tonic + 10) % 12] > 1.15 * g[(tonic + 11) % 12] and g[(tonic + 10) % 12] > 0.4 * g.max():
        scale = 'mixolydian'
    maj_num = lambda pc: (pc * 7 % 12 + 7) % 12 + 1
    key = {'tonic': NOTE[tonic], 'scale': scale, 'camelot': f'{maj_num(tonic)}B' if mode == 'major' else f'{maj_num((tonic + 3) % 12)}A',
           'conf': c2((kr - second) / 0.12)}
    if (tonic, mode) != (cands[0][1], cands[0][2]):
        chords = bar_chords(chroma_bar, bass_chroma, strong, (tonic, mode))
        loop = chord_loop(chords)
    if key['conf'] < 0.4:
        alt = [f'{NOTE[t]} {md}' for _, t, md in scored[1:3]]
        if alt:
            W.append(f'Key is uncertain – could also be {" or ".join(alt)}.')
    sev = [c for c in chords if c is not None and strong[chords.index(c)]]
    if loop:
        lc = chords[loop['at']:loop['at'] + loop['bars']]
        ch = {'roman': ' '.join(roman(c, tonic) for c in lc), 'names': ' '.join(loop['names']), 'bars': loop['bars'],
              'sevenths': c2(sum(c[2] for c in sev) / len(sev)) if sev else 0.0, 'conf': c2(loop['conf'] * min(1, loop['count'] * loop['bars'] / nB * 2))}
    else:
        ch = {'conf': 0}

    # bass
    roots = [c[0] if c is not None else None for c in chords]
    for b in range(nB):                     # no chord in this bar: keep the last one
        if roots[b] is None:
            roots[b] = roots[b - 1] if b and roots[b - 1] is not None else tonic
    pat['bass'] = bass_strings(notes, roots)
    bm = main2(pat['bass'], exact=True)
    flat = [x for b in notes for x in b]
    if bm and len(flat) > 8:
        on = [c for c in bm['pat'] if c not in '.-']
        sh = lambda c: on.count(c) / len(on)
        off = sum(1 for i, c in enumerate(bm['pat']) if c not in '.-' and i % 2) / len(on)
        med = int(np.median([x[1] for x in flat]))
        bass = {'p': bm['pat'], 'conf': bm['conf'], 'on': c2(bm['bars'] / nB),
                'style': ('octave' if sh('o') > 0.3 else 'root' if sh('0') > 0.75 else 'melodic') + (', syncopated' if off > 0.35 else ''),
                'register': NOTE[med % 12] + str(med // 12 - 1), 'noteLen': int(np.median([x[2] for x in flat]))}
    else:
        bass = {'conf': 0}
        W.append('No clear bassline found.')

    # song
    level_bar = {k: np.array([win_mean(full_cs[k], bar[0], bar[16]) for bar in bars]) for k in STEMS}
    blocks, entry, phrase, fit = song_blocks(level_bar)
    song = {'phraseBars': phrase, 'conf': c2(0.5 * fit + 0.5 * phase_conf), 'blocks': [{'n': b['n'], 'bars': b['bars'], 'parts': b['parts']} for b in blocks], 'entry': entry}

    # feel and mix
    HH = np.array([[c != '.' for c in ((pat['chat'][b] or '.' * 16))] for b in range(nB)]) | np.array([[c != '.' for c in ((pat['ohat'][b] or '.' * 16))] for b in range(nB)])
    sw, hits = swing16(bars, env['hat'], HH)
    feel = {'swing16': sw, 'offsetsMs': {}, 'conf': c2(hits / 120)}
    en = {k: float((S[k] ** 2).sum()) for k in STEMS}
    tot = sum(en.values()) + 1e-12
    mix_ = {'loudnessDb': round(10 * float(np.log10((m ** 2).mean() + 1e-12)), 1), 'stemBalance': {k: round(en[k] / tot, 3) for k in STEMS}}

    trust = c2(0.2 * tempo['conf'] + 0.3 * drums['conf'] + 0.2 * bass['conf'] + 0.1 * key['conf'] + 0.1 * ch['conf'] + 0.1 * song['conf'])
    card = {'schema': 'dasco-card@7', 'engine': 'python', 'stems': model, 'file': file, 'style': style, 'trust': trust,
            'grade': 'A' if trust >= 0.7 else 'B' if trust >= 0.5 else 'C', 'legend': LEGEND,
            'tempo': tempo, 'key': key, 'drums': drums, 'bass': bass, 'chords': ch, 'hook': {'conf': 0}, 'song': song, 'feel': feel, 'mix': mix_, 'warnings': W}
    return {'card': card, 'bars': [round(float(b[0]), 3) for b in bars], 'patterns': pat, 'chords': [chord_name(c) for c in chords],
            'sections': [{'n': b['n'], 'start': b['start'], 'bars': b['bars'], 'parts': b['parts']} for b in blocks]}
