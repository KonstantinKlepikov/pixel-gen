from enum import Enum, member

from .core.pixel_art_xl import get_pipe as art_pipe
from .core.pixel_party_xl import get_pipe as party_pipe


class DiffusionModel(Enum):
    ART = member(art_pipe)
    PARTY = member(party_pipe)
