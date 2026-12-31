import pathlib

import pytest

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture
def load_fixture():
    def _load(name: str) -> str:
        with open(FIXTURES / name, encoding="utf-8-sig") as f:
            return f.read()

    return _load


@pytest.fixture
def osu_file():
    """Builds the text of a small osu! map. Without arguments: 120 BPM, slider velocity 1.4, every setting at 5."""
    def _build(objects=(), timing=("0,500,4,2,0,100,1,0",), difficulty=(), events=(), version=14, general=("Mode: 0",)):
        sections = [("General", general), ("Difficulty", difficulty), ("Events", events), ("TimingPoints", timing),
                    ("HitObjects", objects)]
        return "osu file format v%d\n\n" % version + "\n".join(
            "[%s]\n%s\n" % (name, "\n".join(lines)) for name, lines in sections)

    return _build
