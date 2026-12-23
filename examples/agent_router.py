#!/usr/bin/env python3
"""An agent loop that acts only on requests it is sure about.

    python examples/agent_router.py                      # a few built-in requests
    echo "please hold the haze" | python examples/agent_router.py -
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cudaclaw import CudaClaw  # noqa: E402

ACTIONS = {
    "bring the intro lights in later": lambda: "propose: INTRO lights +2 s",
    "bring the intro lights in earlier": lambda: "propose: INTRO lights -2 s",
    "hold the haze": lambda: "propose: haze to 0",
}

requests = sys.stdin if sys.argv[1:] == ["-"] else [
    "could you bring intro lights in later",
    "hold haze",
    "bring the intro lights in",
    "make it more purple",
]

claw = CudaClaw()
for request in map(str.strip, requests):
    found = claw.match(request, ACTIONS)
    if found:
        print(f"{request!r}\n   -> {ACTIONS[found.candidate]()}   (similarity {found.similarity:.2f}, {found.margin:.2f} clear)")
    else:
        near = claw.batch_similarity(request, ACTIONS)[0]["candidate"]
        print(f"{request!r}\n   -> not sure, asking a person (closest: {near!r})")
