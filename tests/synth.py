"""Small synthetic disco tracks with a known answer, for the tests. Deterministic.

    make('a')  ->  {'sr', 'mix' (2, n), 'stems' {drums, bass, vocals, other}, 'truth' {...}}
    python3 tests/synth.py a out.wav      writes the mix as a WAV file
"""
import sys
import wave

import numpy as np

TRACKS = {
    # Am F C G, four on the floor, open hat on the offbeat, octave bass
    'a': dict(bpm=120, key='A minor', prog=[(45, 'Am', [57, 60, 64, 67]), (41, 'F', [57, 60, 65, 69]), (36, 'C', [55, 60, 64, 67]), (43, 'G', [55, 59, 62, 67])],
              kick='9...9...9...9...', snare='....9.......9...', chat='9...9...9...9...', ohat='..9...9...9...9.', bass='0...0.o.0...5.o.',
              form=[('D', 4), ('DB', 4), ('DBC', 8), ('C', 4), ('DBC', 8), ('DB', 4)]),
    # Dm Dm Gm A, 126 BPM, extra kick before the bar, 16th hats, syncopated root-and-fifth bass
    'b': dict(bpm=126, key='D minor', prog=[(38, 'Dm', [57, 62, 65, 69]), (38, 'Dm', [57, 62, 65, 69]), (43, 'Gm', [58, 62, 67, 70]), (45, 'A', [57, 61, 64, 69])],
              kick='9...9...9...9.9.', snare='....9.......9...', chat='9.999.999.999.99', ohat='..9...9...9...9.', bass='0..0..5.0..0.5..',
              form=[('D', 4), ('DB', 4), ('DBC', 8), ('C', 4), ('DBC', 12), ('D', 4)]),
}


def make(name='a', sr=44100):
    T = TRACKS[name]
    rng = np.random.default_rng(7)
    spb = 60 / T['bpm']
    s16 = spb / 4
    nb = sum(n for _, n in T['form'])
    N = int(nb * 4 * spb * sr) + sr
    S = {k: np.zeros((2, N)) for k in ('drums', 'bass', 'vocals', 'other')}

    def add(stem, x, t, pan=0.0, g=1.0):
        i = int(round(t * sr))
        n = min(len(x), N - i)
        if n > 0:
            S[stem][0, i:i + n] += x[:n] * g * (1 - max(0, pan))
            S[stem][1, i:i + n] += x[:n] * g * (1 + min(0, pan))

    def tt(d):
        return np.arange(int(d * sr)) / sr

    def kick():
        t = tt(.25)                                  # 909-like: pitch drop, a little drive, a click on top
        body = np.tanh(2.5 * np.sin(2 * np.pi * (52 * t + 2.5 * (1 - np.exp(-t * 60)))) * np.exp(-t * 14)) / np.tanh(2.5)
        return body + rng.standard_normal(len(t)) * np.exp(-t * 400) * .3

    def snare():
        t = tt(.18)
        return (rng.standard_normal(len(t)) * .6 + np.sin(2 * np.pi * 190 * t) * .5) * np.exp(-t * 22)

    def hat(d):
        t = tt(d)
        x = rng.standard_normal(len(t))
        x = np.diff(np.diff(x, prepend=0), prepend=0)
        return x * np.exp(-t * (4 / d)) * .25

    def tone(f, d, kind):
        t = tt(d)
        if kind == 'bass':
            x = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 6))
            env = np.minimum(1, t * 200) * np.exp(-t * 4) * np.minimum(1, (d - t) * 100)
        else:
            x = sum(np.sin(2 * np.pi * f * k * t) / k ** 1.5 for k in range(1, 8))
            env = np.minimum(1, t * 40) * np.minimum(1, (d - t) * 40)
        return x * env

    def mt(m):
        return 440 * 2 ** ((m - 69) / 12)

    bar = 0
    sections = []
    for kind, n in T['form']:
        sections.append((bar, n, kind))
        for _ in range(n):
            t0 = bar * 4 * spb
            root, _name, ch = T['prog'][bar % len(T['prog'])]
            if 'D' in kind:
                for s in range(16):
                    if T['kick'][s] != '.': add('drums', kick(), t0 + s * s16, 0, .9)
                    if T['snare'][s] != '.': add('drums', snare(), t0 + s * s16, 0, .5)
                    if T['ohat'][s] != '.': add('drums', hat(.22), t0 + s * s16, .2, .8)
                    elif T['chat'][s] != '.': add('drums', hat(.05), t0 + s * s16, -.2, .5)
            if 'B' in kind:
                s = 0
                while s < 16:
                    c = T['bass'][s]
                    if c in '0o5':
                        ln = 1
                        while s + ln < 16 and T['bass'][s + ln] == '-': ln += 1
                        add('bass', tone(mt(root + {'0': 0, 'o': 12, '5': 7}[c]), s16 * (ln + .7), 'bass'), t0 + s * s16, 0, .35)
                    s += 1
            if 'C' in kind:
                for i, m in enumerate(ch):
                    add('other', tone(mt(m), 4 * spb * .98, 'pad'), t0, (i - 1.5) * .4, .08)
            bar += 1
    mix = sum(S.values())
    g = .8 / np.abs(mix).max()
    truth = {k: T[k] for k in ('bpm', 'key', 'kick', 'snare', 'chat', 'ohat', 'bass')}
    truth.update(chords=[p[1] for p in T['prog']], bars=nb, sections=sections, first_beat=0.0)
    return {'sr': sr, 'mix': (mix * g).astype('float32'), 'stems': {k: (v * g).astype('float32') for k, v in S.items()}, 'truth': truth}


def write_wav(path, x, sr):
    w = wave.open(path, 'wb')
    w.setnchannels(x.shape[0]); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((np.clip(x.T, -1, 1) * 32767).astype('<i2').tobytes())
    w.close()


if __name__ == '__main__':
    t = make(sys.argv[1])
    write_wav(sys.argv[2], t['mix'], t['sr'])
