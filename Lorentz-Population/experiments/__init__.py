"""Reuse the adjacent study's geometry and split protocol."""
from pathlib import Path

_here = Path(__file__).resolve().parent
_shared = _here.parents[1] / 'Lorentz-Low-Rank' / _here.name
if not _shared.is_dir():
    raise ImportError('Clone the unified repository with its Lorentz-Low-Rank sibling.')
__path__.append(str(_shared))
