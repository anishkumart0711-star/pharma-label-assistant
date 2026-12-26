"""Find the label passages that match a question. No LLM and no API key needed."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import snowballstemmer

from pharma.vocabulary import CLASSES, EVERYDAY

LABELS_PATH = Path(__file__).resolve().parent.parent / "data" / "labels.json"
PASSAGE_WORDS = 130
SECTION_BONUS = 4.0  # for the section the question points to
RELATED_WEIGHT = 0.6  # for label wording the person didn't type
_stem = snowballstemmer.stemmer("english").stemWord

STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in "
    "into is it its me my of on or our should so than that the their them then there these they "
    "this to was we were what when where which who why will with would you your take taking drug "
    "medicine label say tell about".split()
)

# Words people use, and the label sections where the answer normally is.
INTENTS: list[tuple[str, list[str]]] = [
    (r"side effects?|adverse|common reactions?", ["Adverse reactions", "Stop use"]),
    (
        r"interact\w*|together|combin\w*|(with|and) alcohol|grapefruit",
        ["Drug interactions", "Ask a doctor or pharmacist"],
    ),
    (r"black box|boxed", ["Boxed warning"]),
    (r"overdos\w*|too much|too many", ["Overdosage", "Keep out of reach of children"]),
    (r"pregnan\w*|unborn|expecting", ["Pregnancy", "Pregnancy or breastfeeding"]),
    (
        r"breast\s?-?feed\w*|nursing|lactat\w*",
        ["Lactation", "Nursing mothers", "Pregnancy or breastfeeding"],
    ),
    (r"child\w*|kids?|p(a)?ediatric|infants?|teen\w*", ["Pediatric use"]),
    (r"elderly|older|geriatric|seniors?", ["Geriatric use"]),
    (r"store|storage|stored|temperature|fridge", ["Storage and handling", "How supplied"]),
    (r"dos(e|es|age|ing)|how much|how often|how many", ["Dosage and administration"]),
    (
        r"used for|treats?|indicat\w*|approved for|prescribed for",
        ["Indications and usage", "Purpose"],
    ),
    (
        r"contraindicat\w*|(should|must|can)( ?not|n't) (use|take|be)|who should avoid",
        ["Contraindications", "Do not use"],
    ),
    (r"how does .* work|mechanism|works? in the body", ["Mechanism of action"]),
    (
        r"warnings?|precautions?|risks?|serious",
        ["Boxed warning", "Warnings and precautions", "Warnings"],
    ),
]


@dataclass(frozen=True)
class Passage:
    drug: str
    section: str
    sentences: tuple[str, ...]
    title: str
    url: str

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends and bullets, keeping decimals such as 2.5 whole."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[•])|\s+(?=[•■])", text)
    sentences: list[str] = []
    for part in filter(None, (p.strip() for p in parts)):
        words = part.split()
        # Tables can arrive as one enormous "sentence", so cap the length.
        for i in range(0, len(words), PASSAGE_WORDS):
            sentences.append(" ".join(words[i : i + PASSAGE_WORDS]))
    return sentences


def without_repeats(sections: dict[str, str]) -> dict[str, str]:
    """openFDA repeats subsections such as Pregnancy inside their parent section."""
    result = dict(sections)
    parent = "Use in specific populations"
    if parent in result:
        for name, text in sections.items():
            if name != parent:
                result[parent] = result[parent].replace(text, " ")
    return result


def related_terms(question: str, other_drugs: list[str]) -> list[str]:
    """Label wording for everyday words, and the classes of the other drugs named."""
    extra = [terms for rule, terms in EVERYDAY.items() if re.search(rf"\b({rule})\b", question)]
    extra += [name for name, drugs in CLASSES.items() if set(drugs) & set(other_drugs)]
    return tokenize(" ".join(extra))


def make_passages(label: dict) -> list[Passage]:
    passages = []
    for section, text in without_repeats(label["sections"]).items():
        group: list[str] = []
        for sentence in [*split_sentences(text), None]:
            size = sum(len(s.split()) for s in group)
            if group and (sentence is None or size + len(sentence.split()) > PASSAGE_WORDS):
                passages.append(
                    Passage(
                        drug=label["drug"],
                        section=section,
                        sentences=tuple(group),
                        title=f"{label['drug'].capitalize()}: {section}",
                        url=label["url"],
                    )
                )
                group = []
            if sentence is not None:
                group.append(sentence)
    return passages


class LabelSearch:
    """BM25 keyword search inside the labels of the drugs named in the question."""

    def __init__(self, labels: list[dict], k1: float = 1.4, b: float = 0.6) -> None:
        self.labels = {label["drug"]: label for label in labels}
        self.names = {
            name.lower(): label["drug"]
            for label in labels
            for name in [label["drug"], *label["aliases"]]
        }
        self.passages = [p for label in labels for p in make_passages(label)]
        self.by_drug: dict[str, list[int]] = defaultdict(list)
        self.counts, self.lengths = [], []
        document_frequency: Counter[str] = Counter()
        for i, passage in enumerate(self.passages):
            tokens = tokenize(f"{passage.section} {passage.text}")
            self.by_drug[passage.drug].append(i)
            self.counts.append(Counter(tokens))
            self.lengths.append(len(tokens))
            document_frequency.update(set(tokens))
        total = len(self.passages)
        self.idf = {
            t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in document_frequency.items()
        }
        self.average = sum(self.lengths) / max(total, 1)
        self.k1, self.b = k1, b

    def find_drugs(self, question: str) -> list[str]:
        """Known drugs named in the question, in the order they appear."""
        found = [
            (match.start(), drug)
            for name, drug in self.names.items()
            for match in re.finditer(rf"\b{re.escape(name)}\b", question.lower())
        ]
        return list(dict.fromkeys(drug for _, drug in sorted(found)))

    def _score(self, i: int, terms: dict[str, float], wanted: set[str]) -> float:
        length = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
        score = sum(
            weight * self.idf.get(t, 0) * n * (self.k1 + 1) / (n + length)
            for t, weight in terms.items()
            if (n := self.counts[i][t])
        )
        return score + SECTION_BONUS if self.passages[i].section in wanted else score

    def search(self, question: str, k: int = 6) -> list[Passage]:
        """Best passages. Places are shared equally when several drugs are named."""
        drugs = self.find_drugs(question)
        if not drugs:
            return []
        names = {t for name in self.names for t in tokenize(name)}
        lowered = question.lower()
        wanted = {
            s for rule, sections in INTENTS if re.search(rf"\b({rule})", lowered) for s in sections
        }
        others = [t for t in tokenize(question) if t not in names]
        results: list[Passage] = []
        for drug in drugs:
            # Another drug's name or class is a useful search word inside this label.
            rest = [d for d in drugs if d != drug]
            terms = dict.fromkeys(related_terms(lowered, rest), RELATED_WEIGHT)
            terms |= dict.fromkeys(others + [t for d in rest for t in tokenize(d)], 1.0)
            ranked = sorted(
                ((self._score(i, terms, wanted), -i) for i in self.by_drug[drug]), reverse=True
            )
            share = max(2, k // len(drugs))
            results += [self.passages[-i] for score, i in ranked[:share] if score > 0]
        return results


def load_payload(path: Path = LABELS_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_search() -> LabelSearch:
    return LabelSearch(load_payload()["labels"])
