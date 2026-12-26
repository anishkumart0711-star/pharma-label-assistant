# Pharma label assistant

[![Tests](https://github.com/anishkumart0711-star/pharma-label-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/anishkumart0711-star/pharma-label-assistant/actions/workflows/ci.yml)

Drug labels are long and hard to search. This project finds the passages that match a question and can have Claude write a short answer from them, with a source for each statement.

**[Try the live demo](https://pharma-label-assistant.streamlit.app/)** (search mode; if it is asleep, click the button to wake it and wait about a minute)

> **Not medical advice.** This is a portfolio demo based on US labels. Ask a doctor or pharmacist about your own treatment.

![Search results for warfarin and ibuprofen](docs/search-mode.png)

## Status

| Part | State |
|---|---|
| Label downloader, search, app, MCP server | Working |
| Real FDA label data | 60 medicines, downloaded 26 December 2026 |
| Search quality | Measured, see below |
| Written answers through the Claude API | Built and tested with simulated replies, not yet run live |
| Answer quality | Not measured yet |

## How it works

```mermaid
flowchart LR
    A[openFDA drug labels] --> B[Keep single-ingredient labels]
    B --> C[Split into passages]
    Q[Question] --> D[Find the medicine named]
    D --> E[Rank its passages]
    C --> E
    E --> F[Show passages]
    E -->|with an API key| G[Claude writes an answer with sources]
    E --> H[MCP server for AI assistants]
```

Main decisions:

- **Only the named medicine is searched.** A passage about another drug could be dangerously wrong, so the question has to name a medicine that is covered. Common brand names work too.
- **Combination products are dropped.** An openFDA search for "metformin" also returns sitagliptin with metformin, whose warnings would be wrong for metformin alone.
- **Keyword ranking instead of embeddings.** Labels use fixed terms and section names. BM25 with section hints is free, fast and easy to explain. A small table links everyday words to label wording, such as "lungs" to "pulmonary". Embeddings might handle unexpected wording better and would be the next thing to compare.
- **No source, no answer.** Claude sees only the passages found and must say when they don't cover the question. An answer without a source isn't shown.
- **Costs are capped.** There is one API call per question, with limits per visit and per day, and repeated questions reuse the saved answer.

## Run it

Use Python 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The labels are already in `data/labels.json`. To download the latest versions (no key needed):

```bash
python scripts/download_labels.py
```

This starts search mode. For written answers, add an [Anthropic API key](https://platform.claude.com) as an environment variable or in `.streamlit/secrets.toml`, which Git ignores:

```toml
ANTHROPIC_API_KEY = "your key"
```

Answers use Claude Haiku 5.5. Set the environment variable `CLAUDE_MODEL` to use another model.

### MCP server

`python mcp_server.py` starts a server with two tools, `list_drugs` and `search_drug_labels`. It needs no API key. Example client configuration:

```json
{
  "mcpServers": {
    "pharma-labels": {
      "command": "python",
      "args": ["/full/path/to/pharma-label-assistant/mcp_server.py"]
    }
  }
}
```

## Evaluation

### Search results

Each question has an expected fact, and the score shows how often that fact is in the six passages found.

| Question set | Questions | First version | Current version |
|---|---|---|---|
| Direct, such as "side effects of metformin" | 32 | 100% | 100% |
| Everyday wording, used to improve the search | 25 | 84% | 100% |
| **Held out, written after the improvement** | 25 | 84% | **96%** |

The direct questions made the first version look perfect. Everyday wording showed the real weakness: people say "lungs" where labels say "pulmonary".

The held-out 96% is the fairest number. Its one miss, a question about an "unborn baby", was then fixed, so running the evaluation now shows 100% for that set too. I wrote all the questions for this project, so real users will probably find more gaps.

### Answer quality

`eval/questions.json` also has 8 questions that labels shouldn't answer, such as prices and opinions. These checks need an API key and haven't been run yet.

```bash
python -m eval.run              # search only, free
python -m eval.run --answers    # also written answers, uses API credit
```

| Measure | Question it answers |
|---|---|
| Right section in top 1, 3 and 6 | Does search find the correct part of the label? |
| Expected facts present | Does the answer contain the key fact? |
| Answers with a source | Is every answer cited? |
| Answers supported by label | Does a second model (Claude Sonnet 5.6) find any unsupported claim? |
| Unanswerable questions declined | Does it say so when the label has no answer? |

Results are saved to `reports/evaluation.json`.

## Data

Labels come from the [openFDA drug labeling API](https://open.fda.gov/apis/drug/label/), which [openFDA describes](https://open.fda.gov/license/) as public domain (CC0) unless noted otherwise. Each medicine uses one manufacturer's label, and the app links to the full text on DailyMed. This project is not affiliated with or endorsed by the FDA.

## Limitations

- **One label per medicine.** Other manufacturers, strengths and forms can have different labels.
- **Some labels are old.** They date from December 2018 to December 2026, and 13 of the 60 are more than two years old. The app shows each label's date.
- **Some labels cover one version of a medicine.** The loratadine label, for example, is for a children's product. The app shows the product name.
- **US labels only.** European product information can differ.
- **Labels can be out of date.** openFDA says its labels may not match those on products being sold.
- **Tables lose their layout.** Dose tables become plain text and are harder to read.
- **AI answers can be wrong even with a source.** Always check the passage.

## Project structure

```
app.py                      Streamlit demo
mcp_server.py               MCP server
scripts/download_labels.py  openFDA downloader
pharma/search.py            Passage splitting and ranking
pharma/vocabulary.py        Everyday words and drug classes
data/labels.json            Downloaded labels
pharma/answer.py            Claude API answers with sources
eval/                       Question set and scoring
tests/                      Automated tests
```

## Author

Anish Kumar · [LinkedIn](https://www.linkedin.com/in/anishkumart0711)

Code is available under the [MIT licence](LICENSE).
