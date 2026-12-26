"""Streamlit demo. Run with: streamlit run app.py"""

from __future__ import annotations

import os
import re
import threading
from datetime import UTC, datetime

import anthropic
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from pharma.answer import Answer, AnswerError, write_answer
from pharma.search import LABELS_PATH, Passage, get_search, load_payload

VISITOR_LIMIT = 5  # written answers per visitor session
DAILY_LIMIT = 100  # written answers per day for everyone together
EXAMPLES = [
    "What are the common side effects of metformin?",
    "Can warfarin and ibuprofen be taken together?",
    "Is lisinopril safe during pregnancy?",
]

st.set_page_config(page_title="Pharma label assistant", page_icon=":material/medication:")


def api_key() -> str | None:
    try:
        return st.secrets.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    except StreamlitSecretNotFoundError:
        return os.environ.get("ANTHROPIC_API_KEY")


class AnswerDesk:
    """Shared by all visitors: remembers answers and enforces the daily limit."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.day, self.used = "", 0
        self.saved: dict[str, Answer] = {}

    def reserve(self) -> bool:
        with self.lock:
            today = datetime.now(UTC).date().isoformat()
            if today != self.day:
                self.day, self.used = today, 0
            if self.used >= DAILY_LIMIT:
                return False
            self.used += 1
            return True


@st.cache_resource
def desk() -> AnswerDesk:
    return AnswerDesk()


def plain(text: str) -> str:
    """Show label text literally instead of as Markdown or LaTeX."""
    return re.sub(r"([\\`*_{}\[\]<>#$~|])", r"\\\1", text)


def get_answer(question: str, passages: list[Passage], key: str) -> Answer | str:
    """Return an answer, or a message explaining why there isn't one."""
    shared, normal = desk(), " ".join(question.lower().split())
    if normal in shared.saved:
        return shared.saved[normal]
    if st.session_state.get("answers_used", 0) >= VISITOR_LIMIT:
        return f"You've used the {VISITOR_LIMIT} written answers for this visit."
    if not shared.reserve():
        return "The demo has reached its daily limit for written answers."
    st.session_state["answers_used"] = st.session_state.get("answers_used", 0) + 1
    try:
        client = anthropic.Anthropic(api_key=key, timeout=30, max_retries=1)
        answer = write_answer(question, passages, client=client)
    except AnswerError as error:
        return str(error)
    if len(shared.saved) < 500:
        shared.saved[normal] = answer
    return answer


def show_answer(answer: Answer) -> None:
    if not answer.covered:
        st.warning("The label passages found don't answer this question.")
        return
    if not answer.cited:
        st.warning("This answer has no source, so it isn't shown. See the passages below.")
        return
    text = "".join(
        plain(part.text) + "".join(f" **\\[{n + 1}\\]**" for n in part.sources)
        for part in answer.parts
    )
    st.markdown(text)
    if answer.truncated:
        st.caption("This answer was cut short. Check the passages below.")
    cost = f" · about ${answer.cost_usd:.4f}" if answer.cost_usd is not None else ""
    st.caption(
        f"Written by {answer.model}{cost}. AI can make mistakes, so check the numbered passages."
    )


st.title("Pharma label assistant")
st.write("Ask about a medicine. Answers come only from official FDA drug labels, with sources.")
st.warning(
    "**Not medical advice.** This is a portfolio demo using US labels, which can differ from "
    "current or local ones. Ask a doctor or pharmacist about your own treatment. In an emergency, "
    "call your local emergency number.",
    icon=":material/warning:",
)

if not LABELS_PATH.exists():
    st.info(
        "The label data hasn't been added yet. Run `python scripts/download_labels.py` to "
        "download it from openFDA, then restart the app."
    )
    st.stop()

search = get_search()
with st.expander(f"{len(search.labels)} medicines covered"):
    st.write(", ".join(sorted(search.labels)))


def use_example() -> None:
    if st.session_state["example"]:
        st.session_state["question"] = st.session_state["example"]


st.pills("Try an example", EXAMPLES, key="example", on_change=use_example)
question = st.text_input(
    "Your question",
    key="question",
    max_chars=300,
    placeholder="What are the common side effects of metformin?",
).strip()

if question:
    drugs = search.find_drugs(question)
    passages = search.search(question)
    if not drugs:
        st.info("Name at least one medicine from the list above, for example metformin.")
    elif not passages:
        st.info(f"Nothing in the {' or '.join(drugs)} label matched. Try different words.")
    else:
        key = api_key()
        if key:
            st.subheader("Answer")
            with st.spinner("Reading the label…"):
                result = get_answer(question, passages, key)
            if isinstance(result, Answer):
                show_answer(result)
            else:
                st.info(f"{result} The matching label passages are below.")
        else:
            st.info("Search mode: these are the label passages that best match your question.")

        st.subheader("Label passages")
        for number, passage in enumerate(passages, 1):
            with st.expander(f"[{number}] {passage.title}", expanded=not key and number <= 2):
                st.markdown(plain(passage.text))
                label = search.labels[passage.drug]
                st.caption(
                    f"{plain(label['brand_name'])}, {plain(label['manufacturer'])} · "
                    f"label dated {label['effective_date']} · "
                    f"[Full label on DailyMed]({passage.url})"
                )

st.divider()
st.caption(
    f"Data: openFDA drug labels, downloaded {load_payload()['downloaded']}. "
    "Not affiliated with or endorsed by the FDA."
)
