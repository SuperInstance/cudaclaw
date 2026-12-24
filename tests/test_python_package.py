import json
import subprocess
import sys
from pathlib import Path

import pytest
from cudaclaw import CudaClaw, same_request

ROOT = Path(__file__).resolve().parents[1]
KNOWN = ["bring the intro lights in later", "bring the intro lights in earlier", "hold the haze"]


def run(*args, stdin=""):
    return subprocess.run([sys.executable, *args], cwd=ROOT, input=stdin, capture_output=True, text=True)


@pytest.fixture
def claw():
    return CudaClaw()


def test_similarity_orders_texts_by_shared_words(claw):
    assert claw.similarity("the fleet sails", "the fleet sails") == pytest.approx(1)
    assert claw.similarity("the fleet sails", "the fleet sailed") > claw.similarity("the fleet sails", "crabs on a beach") + 0.1


def test_match_is_right_or_silent(claw):
    assert claw.match("could you bring intro lights in later", KNOWN).candidate == KNOWN[0]
    assert claw.match("Hold haze!", KNOWN).candidate == "hold the haze"
    assert claw.match("bring the intro lights in", KNOWN) is None, "two are equally close"
    for q in ("make it more purple", "", "?!"):
        assert claw.match(q, KNOWN) is None
    assert claw.match("anything", []) is None
    assert claw.match(KNOWN[0], [KNOWN[0], KNOWN[0]]).candidate == KNOWN[0], "a repeated candidate is not its own rival"


@pytest.mark.parametrize("asked, known", [
    ("bring the intro lights in earlier", "bring the intro lights in later"),
    ("do not hold the haze", "hold the haze"),
    ("don\u2019t hold the haze", "hold the haze"),
    ("delete the staging database", "delete the production database"),
    ("stop the web server", "start the web server"),
    ("restore backup 12", "restore backup 13"),
    ("copy staging to production", "copy production to staging"),
])
def test_close_is_not_the_same(claw, asked, known):
    """Alone, so that there is no second candidate to make it hesitate."""
    assert claw.match(asked, [known]) is None
    assert claw.match(asked, [known], loose=True).candidate == known, "which is why it has to be asked for"
    assert claw.match(f"Please, could you {known}?", [known]).candidate == known


def test_no_words_are_not_the_same_words():
    assert not same_request("", "") and not same_request("please", "the")


def test_vectors_are_the_same_in_every_process():
    code = "from cudaclaw import CudaClaw; print(CudaClaw().generate_embedding('the fleet sails').vector)"
    assert run("-c", code).stdout == run("-c", code).stdout != ""


def test_nothing_is_sent_unless_asked(claw, monkeypatch):
    sent = []
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: sent.append(a) or (_ for _ in ()).throw(OSError()))
    claw.generate_embedding("private")
    assert not sent
    CudaClaw("http://plato.invalid").generate_embedding("shared")
    assert len(sent) == 1


@pytest.mark.parametrize("how", [("-m", "cudaclaw"), ("agent.py",), (".",), ("examples/agent_router.py",)])
def test_every_way_in_works(how):
    r = run(*how)
    assert r.returncode == 0 and r.stdout, r.stderr


def test_command_line():
    r = run("-m", "cudaclaw", "match", "hold haze", "--candidates", "-", "--json", stdin="\n".join(KNOWN))
    assert json.loads(r.stdout)["candidate"] == "hold the haze"
    r = run("-m", "cudaclaw", "match", "purple", "--candidates", "examples/known_requests.txt")
    assert r.returncode == 5
