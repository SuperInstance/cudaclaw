#!/usr/bin/env python3
"""Kept so that ``from agent import CudaClaw`` still works. The code is in the ``cudaclaw`` package."""

from cudaclaw import CudaClaw, Embedding, Match  # noqa: F401
from cudaclaw.__main__ import demo, main  # noqa: F401

if __name__ == "__main__":
    main()
