"""Command line:  python -m dasco_analyze song.mp3 [more songs or folders ...]"""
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
    ap = argparse.ArgumentParser(prog='dasco-analyze', description='Separate songs into stems with Demucs and write stem packs (.dasco.zip) for the analyzer page.')
    ap.add_argument('songs', nargs='+', help='audio files, or folders of audio files')
    ap.add_argument('-o', '--out', help='folder for the packs (default: next to each song)')
    ap.add_argument('--model', default='htdemucs', help='htdemucs (default, fast) or htdemucs_ft (cleaner, 4x slower)')
    ap.add_argument('--device', default='auto', help='auto, cpu, cuda or mps')
    ap.add_argument('--stems', metavar='DIR', help='also write full-quality WAV stems into this folder')
    ap.add_argument('--max-minutes', type=float, help='only use the first minutes of each song')
    a = ap.parse_args(argv)

    from .pack import make_pack
    songs = find_songs(a.songs)
    if not songs:
        sys.exit('No audio files found.')
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    failed = 0
    for i, s in enumerate(songs, 1):
        t = time.time()
        out = os.path.join(a.out, os.path.splitext(os.path.basename(s))[0] + '.dasco.zip') if a.out else None
        try:
            out = make_pack(s, out, model=a.model, device=a.device, stems_dir=a.stems, max_seconds=a.max_minutes * 60 if a.max_minutes else None)
            print(f'[{i}/{len(songs)}] {os.path.basename(s)} -> {out}  ({time.time() - t:.0f} s)', flush=True)
        except Exception as e:
            failed += 1
            print(f'[{i}/{len(songs)}] {os.path.basename(s)} failed: {e}', file=sys.stderr, flush=True)
    sys.exit(1 if failed else 0)
