"""Command line:  python -m dasco_analyze                 opens the window in the browser
                 python -m dasco_analyze song.mp3 [...]   analyses without the window"""
import argparse
import os
import sys
import time

AUDIO = ('.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.aif', '.aiff')


def find_songs(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(AUDIO))
        else:
            out.append(p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='dasco-analyze', description='Separate songs into stems with Demucs, analyse them and write a Dasco card (.dasco-card.json) and a stem pack (.dasco.zip) per song.')
    ap.add_argument('songs', nargs='*', help='audio files, or folders of audio files. With no songs, the window opens in your browser')
    ap.add_argument('--share', action='store_true', help='window only: also make a public link (for the phone)')
    ap.add_argument('-o', '--out', help='folder for the packs (default: next to each song)')
    ap.add_argument('--model', default='htdemucs', help='htdemucs (default, fast) or htdemucs_ft (cleaner, 4x slower)')
    ap.add_argument('--device', default='auto', help='auto, cpu, cuda or mps')
    ap.add_argument('--stems', metavar='DIR', help='also write full-quality WAV stems into this folder')
    ap.add_argument('--style', help='style tag for the card: disco, space, french, discohouse, other')
    ap.add_argument('--no-pack', action='store_true', help='do not write the stem pack')
    ap.add_argument('--no-card', action='store_true', help='only separate, do not analyse')
    ap.add_argument('--full', action='store_true', help='also write song.analysis.json with every bar')
    ap.add_argument('--max-minutes', type=float, help='only use the first minutes of each song')
    a = ap.parse_args(argv)
    if not a.songs:
        from .app import launch
        print('Opening the Song Analyzer in your browser. Keep this window open while you use it; close it to stop.', flush=True)
        launch(share=a.share)
        return

    from .pack import make_pack
    songs = find_songs(a.songs)
    if not songs:
        sys.exit('No audio files found.')
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    failed = 0
    for i, s in enumerate(songs, 1):
        t = time.time()
        try:
            r = make_pack(s, a.out, model=a.model, device=a.device, stems_dir=a.stems, max_seconds=a.max_minutes * 60 if a.max_minutes else None,
                          pack=not a.no_pack, card=not a.no_card, full=a.full, style=a.style)
            line = f'[{i}/{len(songs)}] {os.path.basename(s)}  ({time.time() - t:.0f} s)'
            if r['analysis']:
                c = r['analysis']['card']
                line += f"  {c['tempo']['bpm']} BPM · {c['key']['tonic']} {c['key']['scale']} · grade {c['grade']}"
            print(line, flush=True)
            for k in ('card', 'pack'):
                if r[k]:
                    print('    ' + r[k], flush=True)
        except Exception as e:
            failed += 1
            print(f'[{i}/{len(songs)}] {os.path.basename(s)} failed: {e}', file=sys.stderr, flush=True)
    sys.exit(1 if failed else 0)
