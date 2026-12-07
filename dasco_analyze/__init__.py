"""Song analyzer for Disco Dasco, Python side.

    from dasco_analyze import make_pack
    make_pack('song.mp3')            # writes song.dasco-card.json and song.dasco.zip next to the song
"""
from .audio import load_audio
from .stems import separate, STEMS
from .pack import make_pack, write_pack
from .analysis import analyze

__version__ = '0.1.0'
__all__ = ['load_audio', 'separate', 'make_pack', 'write_pack', 'analyze', 'STEMS']
