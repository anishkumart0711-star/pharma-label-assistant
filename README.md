# Pharma label assistant

[![Tests](https://github.com/anishkumart0711-star/pharma-label-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/anishkumart0711-star/pharma-label-assistant/actions/workflows/ci.yml)

Drug labels are long and hard to search. This project finds the passages that match a question and can have Claude write a short answer from them, with a source for each statement.

> **Not medical advice.** This is a portfolio demo based on US labels. Ask a doctor or pharmacist about your own treatment.

## Status

| Part | State |
|---|---|
| Label downloader, search, app, MCP server | Built and tested with invented medicines |
| Real FDA label data (60 medicines planned) | Not added yet |
| Written answers through the Claude API | Built and tested with simulated replies, not yet run live |
| Quality scores | Not measured yet |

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
- **Keyword ranking instead of embeddings.** Labels use fixed terms and section names. BM25 with section hints is free, fast and easy to explain. The evaluation will show whether embeddings are worth adding.
- **No source, no answer.** Claude sees only the passages found and must say when they don't cover the question. An answer without a source isn't shown.
- **Costs are capped.** There is one API call per question, with limits per visit and per day, and repeated questions reuse the saved answer.

## Run it

Use Python 3.13.

```bash
pip install -r requirements.txt
python scripts/download_labels.py    # downloads the labels, no key needed
streamlit run app.py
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

`eval/questions.json` has 32 questions that labels should answer and 8 that they shouldn't, such as prices and opinions.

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
pharma/answer.py            Claude API answers with sources
eval/                       Question set and scoring
tests/                      Automated tests
```

## Author

Anish Kumar · [LinkedIn](https://www.linkedin.com/in/anishkumart0711)

Code is available under the [MIT licence](LICENSE).
