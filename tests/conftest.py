import pytest

from pharma import search
from pharma.search import LabelSearch, load_payload

FIXTURE = search.LABELS_PATH.parent.parent / "tests" / "labels_fixture.json"


@pytest.fixture
def labels() -> LabelSearch:
    return LabelSearch(load_payload(FIXTURE)["labels"])
