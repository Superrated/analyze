"""The easy way in: a window in the browser. Drop songs, press ANALYSE, read the result, download the files.

    python -m dasco_analyze            opens the window (same as the start files in the repo)
    dasco_analyze.app.launch(share=True)   in Colab: prints a link that also works on the phone
"""
import html
import json
import os
import tempfile
import time

STYLES = [('Disco', 'disco'), ('Space disco', 'space'), ('French house', 'french'), ('Disco house', 'discohouse'), ('Other', 'other')]
COL = {'kick': '#ff4fa3', 'snare': '#ff8c42', 'chat': '#8aff80', 'ohat': '#42ffd2', 'bass': '#4fd1ff'}
LBL = {'kick': 'Kick', 'snare': 'Snare', 'chat': 'Closed hat', 'ohat': 'Open hat', 'bass': 'Bass'}

CSS = """
.gradio-container{max-width:860px!important;margin:0 auto!important}
.dd-card{background:#1d1230;color:#f3eaff;border-radius:16px;padding:16px;margin:10px 0;font:15px/1.45 system-ui,sans-serif}
.dd-card h3{margin:0 0 2px;font-size:17px;color:#fff;word-break:break-all}
.dd-tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:8px;margin:10px 0}
.dd-tile{background:#2a1a44;border-radius:12px;padding:8px 10px}
.dd-tile b{display:block;font-size:19px;color:#fff}.dd-tile span{color:#a99bc2;font-size:12px}
.dd-row{display:flex;align-items:center;gap:8px;margin:3px 0}
.dd-row .n{width:74px;flex:none;color:#a99bc2;font-size:12px}
.dd-grid{display:grid;grid-template-columns:repeat(32,1fr);gap:2px;flex:1}
.dd-grid i{display:block;height:18px;border-radius:3px;background:#2c1c48;font-style:normal;font-size:9px;line-height:18px;text-align:center;color:#120a1f;font-weight:700}
.dd-grid i.b{margin-left:3px}
.dd-code{font-family:ui-monospace,Menlo,monospace!important;font-size:11px;color:#a99bc2;word-break:break-all;margin:0 0 6px 82px;font-variant-ligatures:none}
.dd-dim{color:#a99bc2;font-size:13px}.dd-warn{color:#ffd166;font-size:13px}
.dd-blocks{display:flex;gap:3px;margin-top:6px}.dd-blocks div{background:#2a1a44;border-radius:8px;padding:5px 4px;font-size:11px;text-align:center;overflow:hidden;min-width:0}
.dd-blocks div{color:#a99bc2!important}.dd-blocks div b{display:block;color:#fff!important}
.dd-card b.ch{color:#fff!important;font-size:17px}
.dd-err{background:#3a1420;color:#ffb3b3;border-radius:12px;padding:12px;margin:10px 0}
"""


def _grid(pat, color):
    cells = []
    for i, c in enumerate(pat):
        on, hold = c not in '.-', c == '-'
        style = f'background:{color}' + (';opacity:%.2f' % (0.45 + 0.55 * int(c) / 9) if c.isdigit() else '') if on else (f'background:{color};opacity:.3' if hold else '')
        txt = c if on and not c.isdigit() else ''
        cells.append(f'<i class="{"b" if i % 4 == 0 and i else ""}" style="{style}">{html.escape(txt)}</i>')
    return '<div class="dd-grid">' + ''.join(cells) + '</div>'


def card_html(c):
    """One song's card as a picture: tiles, step grids, chords, blocks."""
    e = html.escape
    dots = lambda v: '●' * round(v * 3) + '○' * (3 - round(v * 3))
    t = [(f"{c['tempo']['bpm']:.0f}", 'BPM ' + dots(c['tempo']['conf'])), (f"{c['key']['tonic']} {c['key']['scale']}", f"Key {c['key']['camelot']} " + dots(c['key']['conf'])),
         (c['grade'], f"Trust {round(c['trust'] * 100)}%"), (f"{c['feel']['swing16']}%", 'Swing'), (c['drums'].get('kit') or '–', 'Kick type')]
    out = [f'<div class="dd-card"><h3>{e(c["file"])}</h3><div class="dd-tiles">' + ''.join(f'<div class="dd-tile"><b>{e(str(a))}</b><span>{e(b)}</span></div>' for a, b in t) + '</div>']
    rows = [(k, c['drums'][k]['p']) for k in ('kick', 'snare', 'chat', 'ohat') if k in c['drums']]
    if c['bass'].get('p'):
        rows.append(('bass', c['bass']['p']))
    if rows:
        out.append('<div class="dd-dim" style="margin-bottom:4px">Main patterns, 2 bars, one box per 16th</div>')
    for k, p in rows:
        out.append(f'<div class="dd-row"><span class="n">{LBL[k]}</span>{_grid(p, COL[k])}</div><div class="dd-code">{e(p)}</div>')
    if c['bass'].get('p'):
        out.append(f'<div class="dd-dim">Bass: {e(c["bass"]["style"])}, around {e(c["bass"]["register"])} · 0 root, o octave, 3 third, 5 fifth, b seventh</div>')
    if c['chords'].get('names'):
        out.append(f'<div style="margin-top:8px"><b class="ch">{e(c["chords"]["names"])}</b> <span class="dd-dim">· {e(c["chords"]["roman"])} · {c["chords"]["bars"]}-bar loop</span></div>')
    bl = c['song']['blocks']
    if bl:
        out.append('<div class="dd-blocks">' + ''.join(f'<div style="flex:{b["bars"]}"><b>{e(b["n"])}</b>{b["bars"]} bars<br>{e(" + ".join(b["parts"]) or "–")}</div>' for b in bl) + '</div>')
    for w in c['warnings']:
        out.append(f'<div class="dd-warn">⚠ {e(w)}</div>')
    return ''.join(out) + '</div>'


RESULTS = os.environ.get('DASCO_RESULTS') or os.path.join(tempfile.gettempdir(), 'dasco-results')


def recent(limit=10):
    """Songs that were finished earlier (newest first), so a dropped connection does not lose them."""
    found = []
    if os.path.isdir(RESULTS):
        for d in os.listdir(RESULTS):
            for f in os.listdir(os.path.join(RESULTS, d)):
                if f.endswith('.dasco-card.json'):
                    found.append(os.path.join(RESULTS, d, f))
    found.sort(key=os.path.getmtime, reverse=True)
    cards, files = [], []
    for f in found[:limit]:
        try:
            with open(f, encoding='utf-8') as fh:
                cards.append(card_html(json.load(fh)))
        except Exception:
            continue
        files.append(f)
        pack = f[:-len('-card.json')] + '.zip'
        if os.path.exists(pack):
            files.append(pack)
    return cards, files


def build():
    import gradio as gr
    from .pack import make_pack

    def run(files, style, clean, want_pack, progress=gr.Progress(track_tqdm=True)):
        if not files:
            yield '<div class="dd-err">Choose one or more songs first.</div>', None
            return
        os.makedirs(RESULTS, exist_ok=True)
        out_dir = tempfile.mkdtemp(prefix=time.strftime('%Y%m%d-%H%M%S-'), dir=RESULTS)
        from .stems import pick_device
        fast = pick_device() != 'cpu'
        cards, downloads = [], []
        for i, f in enumerate(files):
            path = f if isinstance(f, str) else f.name
            name = os.path.basename(path)
            t = time.time()
            head = f'Song {i + 1} of {len(files)} · {name} · '

            def stage(frac, text, i=i, head=head):
                progress((i + frac) / len(files), desc=head + text + ('' if fast else ' · no graphics card, so a few minutes per song'))
            try:
                r = make_pack(path, out_dir, model='htdemucs_ft' if clean else 'htdemucs', style=style, pack=want_pack, on_stage=stage, progress=True)
                cards.append(card_html(r['analysis']['card']) + f'<div class="dd-dim">Done in {time.time() - t:.0f} s.</div>')
                downloads += [p for p in (r['card'], r['pack']) if p]
            except Exception as ex:                                  # show it in the window, keep going with the next song
                cards.append(f'<div class="dd-err"><b>{html.escape(name)}</b> could not be analysed: {html.escape(str(ex))}</div>')
            yield ''.join(cards), downloads or None
        progress(1, desc='Done')

    with gr.Blocks(title='Disco Dasco · Song Analyzer') as ui:
        gr.Markdown('# 🪩 Disco Dasco · Song Analyzer\nDrop your songs, press **ANALYSE**. Nothing leaves this computer.')
        files = gr.File(label='Songs (MP3, WAV, FLAC, M4A)', file_count='multiple', file_types=['audio'])
        with gr.Row():
            style = gr.Dropdown(STYLES, value='disco', label='Style')
            clean = gr.Checkbox(False, label='Extra clean stems (4× slower)')
            want_pack = gr.Checkbox(True, label='Also make a stem pack for the analyzer page')
        go = gr.Button('ANALYSE', variant='primary')
        result = gr.HTML()
        downloads = gr.File(label='Your files: Dasco cards (.json) and stem packs (.zip)', file_count='multiple', interactive=False)
        again = gr.Button('Connection dropped? Show the songs that are finished')

        def show_recent():
            cards, fs = recent()
            return (''.join(cards) if cards else ''), (fs or None)
        go.click(run, [files, style, clean, want_pack], [result, downloads])
        again.click(show_recent, None, [result, downloads])
        ui.load(show_recent, None, [result, downloads])
    return ui


def launch(share=False, inbrowser=True, **kw):
    """Opens the window. share=True gives a public link for an hour or two (for Colab and the phone)."""
    import gradio as gr
    return build().queue().launch(share=share, inbrowser=inbrowser, css=CSS, theme=gr.themes.Soft(primary_hue='pink', neutral_hue='purple'), **kw)
