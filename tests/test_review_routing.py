import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_routing  # noqa: E402


def test_selftest():
    review_routing.selftest()
