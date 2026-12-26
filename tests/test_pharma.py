import asyncio
import json

import anthropic
import httpx2
import pytest

import mcp_server
from eval.run import evaluate_search, has_facts
from pharma.answer import NOT_COVERED, AnswerError, write_answer
from pharma.search import LABELS_PATH, related_terms, split_sentences, without_repeats
from scripts.download_labels import choose, simplify


def fake_claude(content, status=200, stop_reason="end_turn"):
    """A real Anthropic client whose network replies are faked. Records what was sent."""
    sent = []

    def reply(request):
        sent.append(json.loads(request.content))
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 2000, "output_tokens": 100},
        }
        error = {"type": "error", "error": {"type": "authentication_error", "message": "no"}}
        return httpx2.Response(status, json=body if status == 200 else error)

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(reply))
    return anthropic.Anthropic(api_key="test", http_client=http, max_retries=0), sent


@pytest.mark.parametrize(
    "question, section",
    [
        ("What are the side effects of Exabrand?", "Adverse reactions"),
        ("How much examplol can I take?", "Dosage and administration"),
        ("How should examplol be stored?", "Storage and handling"),
        ("What is the black box warning for examplol?", "Boxed warning"),
    ],
)
def test_search_finds_the_right_section(labels, question, section):
    top = labels.search(question)[0]
    assert (top.drug, top.section) == ("examplol", section)


def test_two_drugs_both_get_passages(labels):
    found = labels.search("Can I take examplol and testarin together?")
    assert {p.drug for p in found} == {"examplol", "testarin"}


def test_everyday_words_match_label_wording(labels):
    assert related_terms("can it damage my kidneys?", [])[0] == "renal"
    assert "nsaid" in related_terms("safe with this?", ["ibuprofen"])


def test_repeated_subsections_are_removed():
    sections = {"Pregnancy": "Avoid.", "Use in specific populations": "8 Uses. Avoid. End."}
    assert "Avoid." not in without_repeats(sections)["Use in specific populations"]


def test_unknown_drug_returns_nothing(labels):
    assert labels.search("What are the side effects of unknownium?") == []


def test_drug_names_match_whole_words_only(labels):
    assert labels.find_drugs("examplolic acid") == []


def test_sentences_keep_decimals_whole():
    assert split_sentences("Take 2.5 mg. Then rest.") == ["Take 2.5 mg.", "Then rest."]


def test_answer_has_sources_and_cost(labels):
    passages = labels.search("What is the examplol dose?")
    citation = {
        "type": "search_result_location",
        "cited_text": "Take 2.5 mg once daily.",
        "search_result_index": 0,
        "start_block_index": 0,
        "end_block_index": 1,
        "source": "https://example.com/a",
        "title": "x",
    }
    client, sent = fake_claude(
        [{"type": "text", "text": "2.5 mg once daily.", "citations": [citation]}]
    )
    answer = write_answer("What is the examplol dose?", passages, client=client)
    assert answer.covered and answer.cited == [0]
    assert answer.cost_usd == pytest.approx(0.00025)
    blocks = sent[0]["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["search_result"] * len(passages) + ["text"]
    assert len(sent) == 1


def test_answer_reports_when_label_does_not_cover_it(labels):
    client, _ = fake_claude([{"type": "text", "text": NOT_COVERED}])
    answer = write_answer("examplol price", labels.search("examplol dose"), client=client)
    assert not answer.covered and answer.text == ""


def test_no_passages_means_no_api_call():
    client, sent = fake_claude([])
    assert not write_answer("anything", [], client=client).covered
    assert sent == []


def test_bad_key_gives_a_safe_message(labels):
    client, _ = fake_claude([], status=401)
    with pytest.raises(AnswerError, match="not accepted"):
        write_answer("examplol dose", labels.search("examplol dose"), client=client)


def test_downloader_skips_combination_products():
    def label(substances, set_id):
        return {
            "set_id": set_id,
            "effective_time": "20260101",
            "warnings": ["w  w"],
            "openfda": {"substance_name": substances, "product_type": ["RX"]},
        }

    results = [label(["SITAGLIPTIN", "METFORMIN"], "combo"), label(["METFORMIN"], "single")]
    chosen = choose(results, "metformin")
    assert chosen["set_id"] == "single"
    assert simplify(chosen, "metformin")["sections"] == {"Warnings": "w w"}
    assert choose(results[:1], "metformin") is None


def test_fact_check_accepts_alternatives():
    assert has_facts("Risk to the Fetus", [["fetal", "fetus"]])
    assert not has_facts("Risk", [["fetal", "fetus"]])


def test_mcp_tools(labels, monkeypatch):
    monkeypatch.setattr(mcp_server, "get_search", lambda: labels)
    tools = asyncio.run(mcp_server.server.list_tools())
    assert {t.name for t in tools} == {"list_drugs", "search_drug_labels"}
    assert mcp_server.search_drug_labels("examplol dose")[0]["section"].startswith("Dosage")


needs_data = pytest.mark.skipif(not LABELS_PATH.exists(), reason="labels not downloaded")


@needs_data
def test_search_quality_does_not_drop():
    questions = json.loads((LABELS_PATH.parent.parent / "eval/questions.json").read_text())
    for group in questions["answerable"].values():
        assert evaluate_search(group)["expected_fact_in_top_6"] >= 0.9


@needs_data
def test_app_works_without_a_key(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_input(key="question").set_value("What is metformin used for?").run()
    assert not app.exception
    assert any("Label passages" in h.value for h in app.subheader)


def test_app_explains_missing_data(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("pharma.search.LABELS_PATH", tmp_path / "missing.json")
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    assert "download_labels.py" in app.info[0].value
