# Disco Dasco · Song Analyzer

Learns from real disco and house tracks what [Disco Dasco](https://github.com/Superrated/Dasco) should play:
tempo, key, chords, drum and bass patterns, song blocks.

There are two parts.

| Part | What it does | Where it runs |
| --- | --- | --- |
| `dasco_analyze/` (Python) | Splits a song into drums, bass, vocals and other with **Demucs**, then analyses the clean stems. Writes a Dasco card and a stem pack. | Your computer, or Google Colab |
| `index.html` (the page) | The original analyzer: all screens, players, the corpus and the Rulebook. Opens plain audio files, and stem packs from the Python part. | Any browser, also on the phone |

## The easy way: a window in your browser

**On your computer.** Download this repository (green **Code** button, **Download ZIP**, unpack it) and double-click:

- Windows: `start-windows.bat`
- Mac: `start-mac.command` (the first time: right-click, **Open**)
- Linux: `start-linux.sh`

The first start installs everything and takes a few minutes. After that a page opens in your browser:
drop your songs, press **ANALYSE**, read the result, download the cards and stem packs. Songs stay on your computer.
You need Python 3.9 or newer from https://www.python.org/downloads/ (the start file tells you if it is missing).

**On the phone, through Google Colab.** Open
https://colab.research.google.com/github/Superrated/analyze/blob/main/notebooks/dasco_analyze.ipynb,
choose the T4 GPU runtime, press the play button once and tap the link that ends in `gradio.live`. Same window, on Google's computer.

## Python: the command line

```
pip install git+https://github.com/Superrated/analyze
python -m dasco_analyze                       # opens the window
python -m dasco_analyze song.mp3              # no window: one or several songs, or a folder
```

Next to each song you get:

- `song.dasco-card.json`: the Dasco card (tempo, key, 2-bar drum and bass patterns, chord loop, song blocks, a trust grade).
- `song.dasco.zip`: the stem pack. Open it in the page to see and hear everything with the Demucs stems.

Useful options: `-o FOLDER` (where to write), `--stems FOLDER` (full-quality WAV stems), `--style disco`,
`--model htdemucs_ft` (a little cleaner, four times slower), `--full` (every bar as `song.analysis.json`),
`--no-pack`, `--no-card`, `--max-minutes 7`.

Speed: about half the length of the song on a 4-core computer without a graphics card, much faster with one.
The first run downloads the Demucs model (about 80 MB). MP3, WAV, FLAC and OGG open directly; M4A and AAC need `ffmpeg`.

## The page

Open `index.html` (it is one file, nothing to install). Choose an MP3 or WAV for the built-in analysis,
or a `.dasco.zip` stem pack to analyse the Demucs stems instead. The summary shows which stems were used.

## What the Python analysis does

All in `dasco_analyze/analysis.py`:

| Step | How |
| --- | --- |
| Stems | Demucs hybrid transformer (`stems.py`) |
| Beats | librosa beat tracking on the drum stem, then the kick decides whether the beats sit on or between the hits |
| Bars | backbeat on 2 and 4, chord changes and parts coming in on beat 1 |
| Drums | kick, snare, closed and open hat per 16th from the drum stem, as text with velocities 1-9 |
| Bass | pitch per 16th from the bass stem (pYIN plus an octave check), as Dasco letters relative to the chord |
| Key and chords | chroma of the harmony stems, the bass points at the root; chord loop with roman numerals |
| Song blocks | which stems play in which bars: intro, verse, main, breakdown, outro |

Pattern text is the same as in Dasco: one character per 16th. Drums: digits are velocities, `.` is a rest.
Bass: `0` root, `o` octave, `3` third, `5` fifth, `b` seventh, `L` leading note, `-` hold.

Not in Python yet (still only in the page): percussion and guitar stabs, hooks and melody, build-ups and drops,
sound and mix targets, the corpus and the Rulebook.

## Tests

```
python3 tests/run.py            # everything, about 1.5 minutes
python3 tests/run.py analysis   # only the tests whose names contain this word
```

`tests/synth.py` makes small disco tracks with a known answer (tempo, key, chords, every pattern, every block).
The tests check that the Python analysis finds that answer, that packs are well formed, that the whole command
works with real Demucs stems, and that the page opens both plain files and packs without errors.
The page tests need `pip install playwright && python3 -m playwright install chromium`.
