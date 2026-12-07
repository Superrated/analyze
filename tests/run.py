#!/usr/bin/env python3
"""Song analyzer test suite.

  python3 tests/run.py              run every test
  python3 tests/run.py page key     run only the tests whose names contain these words

The analysis tests use synthetic disco tracks with a known answer (tests/synth.py).
The page tests open index.html in headless Chromium: pip install playwright && python3 -m playwright install chromium
(set CHROMIUM=/path/to/chrome to use a browser that is already installed).
The Demucs test downloads the model the first time (about 80 MB) and is skipped when that is not possible.
"""
import json
import os
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import synth  # noqa: E402

TESTS = []
TMP = tempfile.mkdtemp(prefix='dasco-analyze-')


def test(fn):
    TESTS.append(fn)
    return fn


class Fail(Exception):
    pass


class Skip(Exception):
    pass


def check(ok, msg):
    if not ok:
        raise Fail(msg)


def hits(p):
    return [i for i, c in enumerate(p or '') if c not in '.-']


RELATIVE = {'A minor': 'C major', 'D minor': 'F major'}
_CACHE = {}


def track(name):
    if name not in _CACHE:
        _CACHE[name] = synth.make(name)
    return _CACHE[name]


def analysed(name):
    from dasco_analyze import analyze
    k = 'an-' + name
    if k not in _CACHE:
        t = track(name)
        _CACHE[k] = analyze(t['mix'], t['sr'], t['stems'], t['sr'], file=name + '.wav')
    return _CACHE[k]


# ---------------------------------------------------------------- the analysis, against the known answer

def check_track(name):
    T, r = track(name)['truth'], analysed(name)
    c = r['card']
    check(abs(c['tempo']['bpm'] - T['bpm']) < 1, f"tempo {c['tempo']['bpm']} != {T['bpm']}")
    check(len(r['bars']) == T['bars'], f"{len(r['bars'])} bars, expected {T['bars']}")
    check(abs(r['bars'][0]) < 0.05, f"first bar starts at {r['bars'][0]} s, expected 0")
    for k in ('kick', 'snare', 'ohat'):
        want = hits(T[k] * 2)
        got = hits((c['drums'].get(k) or {}).get('p'))
        check(got == want, f'{k}: hits on {got}, expected {want}')
    want = [i for i in hits(T['chat'] * 2) if i not in hits(T['ohat'] * 2)]
    got = hits((c['drums'].get('chat') or {}).get('p'))
    check(got == want, f'closed hat: hits on {got}, expected {want}')
    want = {i: ch for i, ch in enumerate(T['bass'] * 2) if ch not in '.-'}
    got = {i: ch for i, ch in enumerate(c['bass'].get('p', '')) if ch not in '.-'}
    check(got == want, f'bass: {c["bass"].get("p")} does not match {T["bass"] * 2}')
    names = [n.replace('maj7', '').replace('7', '') for n in c['chords'].get('names', '').split()]
    check(names == T['chords'], f'chords {names} != {T["chords"]}')
    key = f"{c['key']['tonic']} {'minor' if c['key']['scale'] in ('minor', 'dorian') else 'major'}"
    check(key in (T['key'], RELATIVE[T['key']]), f'key {key}, expected {T["key"]} (or its relative)')
    PART = {'D': 'drums', 'B': 'bass', 'C': 'chords'}
    want = [(n, sorted(PART[x] for x in kind)) for _, n, kind in T['sections']]
    got = [(b['bars'], sorted(b['parts'])) for b in c['song']['blocks']]
    check(got == want, f'song blocks {got} != {want}')
    check(c['grade'] == 'A', f"grade {c['grade']} on a clean test track")


@test
def analysis_track_a():
    """120 BPM, Am F C G, four on the floor, octave bass: every pattern, chord and block is found."""
    check_track('a')


@test
def analysis_track_b():
    """126 BPM, Dm Dm Gm A, extra kick, 16th hats, syncopated bass: every pattern, chord and block is found."""
    check_track('b')


@test
def analysis_offbeat_hats_do_not_move_the_beat():
    """Loud open hats between the beats: the beats still sit on the kick."""
    r = analysed('a')
    k = (r['card']['drums'].get('kick') or {}).get('p', '')
    check(hits(k)[:4] == [0, 4, 8, 12], f'kick pattern {k}: the grid is off the beat')


# ---------------------------------------------------------------- packs and the command

@test
def pack_roundtrip():
    """A stem pack holds pack.json, the mix and four stems, readable as FLAC."""
    import zipfile, io
    import soundfile as sf
    from dasco_analyze import write_pack
    t = track('a')
    p = write_pack(os.path.join(TMP, 'a.dasco.zip'), t['mix'], t['sr'], t['stems'], t['sr'], 'a.wav', 'truth')
    z = zipfile.ZipFile(p)
    check(sorted(z.namelist()) == ['bass.flac', 'drums.flac', 'mix.flac', 'other.flac', 'pack.json', 'vocals.flac'], f'pack holds {z.namelist()}')
    info = json.loads(z.read('pack.json'))
    check(info['schema'] == 'dasco-pack@1' and info['file'] == 'a.wav', f'pack.json {info}')
    x, sr = sf.read(io.BytesIO(z.read('drums.flac')))
    check(sr == 22050 and x.ndim == 1 and abs(len(x) / sr - t['mix'].shape[1] / t['sr']) < 0.05, f'drums.flac: rate {sr}, shape {x.shape}')


@test
def demucs_end_to_end():
    """The command on a WAV file: Demucs stems, card and pack; the card still matches the known answer."""
    try:
        from dasco_analyze.stems import separate
        import numpy as np
        separate(np.zeros((2, 44100), dtype='float32'), 44100)
    except Exception as e:
        raise Skip(f'Demucs model not available here ({str(e)[:80]})')
    from dasco_analyze.cli import main
    t = track('b')
    wav = os.path.join(TMP, 'b.wav')
    synth.write_wav(wav, t['mix'], t['sr'])
    try:
        main([wav, '-o', os.path.join(TMP, 'out')])
    except SystemExit as e:
        check(not e.code, 'the command reported a failure')
    c = json.load(open(os.path.join(TMP, 'out', 'b.dasco-card.json')))
    check(os.path.exists(os.path.join(TMP, 'out', 'b.dasco.zip')), 'no stem pack written')
    T = t['truth']
    check(abs(c['tempo']['bpm'] - T['bpm']) < 1, f"tempo {c['tempo']['bpm']}")
    for k in ('kick', 'snare'):
        check(hits(c['drums'][k]['p']) == hits(T[k] * 2), f"{k} {c['drums'][k]['p']}")
    check(c['chords'].get('names') == 'Dm Dm Gm A', f"chords {c['chords'].get('names')}")


@test
def window_builds_and_draws_a_card():
    """The drop-your-songs window can be built, and a card is drawn with its step grids."""
    try:
        from dasco_analyze.app import build, card_html
        build()
    except ImportError:
        raise Skip('gradio is not installed')
    h = card_html(analysed('a')['card'])
    check(h.count('class="dd-grid"') == 5, 'expected 5 pattern grids (kick, snare, two hats, bass)')
    check('Am F C G' in h and 'breakdown' in h, 'chords or song blocks missing from the card')


# ---------------------------------------------------------------- the analyzer page

def browser():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise Skip('playwright is not installed')
    if 'pw' not in _CACHE:
        _CACHE['pw'] = sync_playwright().start()
        _CACHE['br'] = _CACHE['pw'].chromium.launch(executable_path=os.environ.get('CHROMIUM') or None, args=['--autoplay-policy=no-user-gesture-required'])
    return _CACHE['br']


def page_run(file):
    pg = browser().new_page(viewport={'width': 390, 'height': 844})
    errs = []
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.goto('file://' + os.path.join(ROOT, 'index.html'))
    pg.wait_for_timeout(400)
    pg.set_input_files('#file', file)
    pg.wait_for_function("() => { try { const c = JSON.parse(localStorage.getItem('dda-corpus-v2') || '[]'); return c[0] && c[0].card && c[0].rules; } catch (e) { return false; } }", timeout=240000)
    card = pg.evaluate("() => JSON.parse(localStorage.getItem('dda-corpus-v2'))[0].card")
    summary = pg.inner_text('#summary')
    pg.close()
    return card, summary, errs


@test
def page_plain_wav():
    """The page still analyses a plain audio file with its built-in stems, without errors."""
    t = track('a')
    wav = os.path.join(TMP, 'a.wav')
    synth.write_wav(wav, t['mix'], t['sr'])
    card, summary, errs = page_run(wav)
    check(not errs, f'page errors: {errs[:3]}')
    check(card['file'] == 'a.wav' and 'built-in (HPSS)' in summary, f'summary: {summary[-80:]}')


@test
def page_stem_pack():
    """The page opens a stem pack and analyses the stems inside it."""
    from dasco_analyze import write_pack
    t = track('a')
    p = write_pack(os.path.join(TMP, 'a.dasco.zip'), t['mix'], t['sr'], t['stems'], t['sr'], 'a.wav', 'truth')
    card, summary, errs = page_run(p)
    check(not errs, f'page errors: {errs[:3]}')
    check(card['file'] == 'a.wav', f"card is for {card['file']}")
    check('stem pack (truth)' in summary, f'summary: {summary[-80:]}')
    check(card['mix']['stemBalance']['vocals'] < 0.01, f"vocals {card['mix']['stemBalance']['vocals']} in a track without vocals")


# ---------------------------------------------------------------- runner

def main():
    words = [w.lower() for w in sys.argv[1:]]
    run = [t for t in TESTS if not words or any(w in t.__name__ for w in words)]
    failed = 0
    for t in run:
        t0 = time.time()
        try:
            t()
            print(f'ok    {t.__name__}  ({time.time() - t0:.0f} s)', flush=True)
        except Skip as e:
            print(f'skip  {t.__name__}: {e}', flush=True)
        except Fail as e:
            failed += 1
            print(f'FAIL  {t.__name__}: {e}', flush=True)
        except Exception:
            failed += 1
            print(f'FAIL  {t.__name__}:\n{traceback.format_exc()}', flush=True)
    if 'pw' in _CACHE:
        _CACHE['br'].close()
        _CACHE['pw'].stop()
    print(f'\n{len(run) - failed} of {len(run)} passed' if not failed else f'\n{failed} of {len(run)} FAILED')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
