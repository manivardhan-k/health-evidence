# Architecture and reproduction guide

[Overview](../README.md) · [Experiment log](experiments.md) · [48 paired replies](answers.md)

The application has two retrieval units. Everyday questions use **papers** so the reader can see the methods and results together. The detailed workflow uses **passages** so it can search precisely and check individual claims. The two paths share the chat interface.

## From a question to a study

1. [Streamlit](../app.py) records the selected source, paper limit and optional mode for the turn. [Conversation handling](../evidence_agent/conversation.py) resolves follow-ups when possible. [Safety routing](../evidence_agent/safety.py) uses rules and local classification for general research, personal care, urgent requests and unrelated topics. A mistaken clarification can end a search before retrieval.
2. [Live PubMed search](../evidence_agent/live_pubmed.py) plans terms for the exposure, comparator, outcome and context. The app can relax the search, combine alternatives, request more focused terms and search titles. It deduplicates PubMed IDs within a budget of 100 papers by default, optionally 200. Records with no usable abstract, retractions and incompatible study populations can be excluded. A failed request, empty pool and rejected finding are different outcomes.
3. Everyday search is for eligible human-health questions. Named studies, some comparative requests, prevalence, statistical adjustment and evidence-first requests have other routes. When an everyday comparison yields no verified finding, the app states that the comparison remains unresolved. [MedlinePlus](../evidence_agent/medlineplus.py) can supply a shared fact if the same passage supports both options, or separate guidance if that fails. Background facts cannot establish a winner.
4. The [everyday ranker](../evidence_agent/everyday.py) scores three views with the MS MARCO MiniLM cross-encoder. Each uses the title, either alone or with the first 710 or final 720 characters of the abstract. For each view a study earns `1 / (10 + zero_based_rank)`. The sum sets the initial order. The closest three keep their positions. Among nearby results, reviews and then trials get preference for the remaining slots.

### Worked example

For [K08](answers.md#k08), the old title query required an outcome phrase such as sleep onset in the title. The new alternative accepts the topic plus a distinct comparator term in the title and the outcome in title or abstract. A book comparison with sleep onset in the abstract can now qualify. The eligible pool grew from 48 to 50 and the relevant trial ranked first. The rule uses terms supplied by the search planner. A shared or missing comparator gives it little to work with.

## Who writes and who checks

| Branch | Selection and writing | What is checked |
| --- | --- | --- |
| Local everyday | Gemma sees excerpts from up to 10 papers, proposes a first choice and a backup, then reads one abstract at a time. | A separate call with the same model checks the question, paper and answer. The first draft and correction share one plain-language format. Unsupported drafts can receive one correction and another review. An alternate paper must stand on its own. |
| [Gemini experiment](../evidence_agent/gemini_reader.py) | The model receives up to 15 abstracts with globally numbered sentences. Zero declines selection. A second request contains the question, the selected result and its paper, without the selector’s notes. | The application resolves the sentence ID, validates structured output and builds the citation. The model classifies the match. This path has no independent semantic fact-check of every paraphrase. Temporary unavailability can trigger a labeled local fallback. Invalid selections and content refusals do not trigger that fallback. |
| Detailed and saved | [Hybrid retrieval](../evidence_agent/retrieval.py) combines BM25 in the report workflow with MiniLM passage embeddings in Chroma. A cross-encoder reranks candidates. [LangGraph](../evidence_agent/workflow.py) can retrieve again, draft, verify and recover a supported excerpt. | [DeBERTa](../evidence_agent/verifier.py) checks entailment, contradiction or insufficient support. Additional logic covers comparisons, numbers, units and scope. Titles can supply study context. An optional second live citation review is off by default. |
| Evidence-first | The experimental switch requests original evidence. The selector identifies source sentences and a local reviewer checks relevance. | [Study checks](../evidence_agent/study_scope.py) can constrain identity and visits. Quote fidelity alone cannot show that a finding answers the question. Generated MedlinePlus guidance is disabled on this route. |

[Report rendering](../evidence_agent/report.py) and the chat UI separate main findings from material available only in Sources. The final evaluation credits the visible reply. Seeing the right article in Sources cannot rescue an inaccurate answer.

## Configuration and data boundaries

| Setting | Purpose |
| --- | --- |
| `NCBI_EMAIL`, optional `NCBI_API_KEY` | Contact and access settings for PubMed requests |
| `EVERYDAY_MODEL` | Overrides the default `gemma4:12b` reader |
| `EVIDENCE_REVIEW_MODEL` | Overrides the quote reviewer where supported. Default is `qwen3.5:4b-q4_K_M`. Local Qwen3 4B also serves routing and drafting. |
| `LIVE_CITATION_REVIEW=1` | Experimental additional review on eligible live generated claims |
| `GEMINI_API_KEY` and `ENABLE_GEMINI_RESEARCH=1` | Enable the optional Gemini control in Settings. It applies to eligible questions, follow-ups and retries in the current chat. |

Use the [setup instructions](../README.md#run-locally). The local model service handles inference by default. Live search still transmits search terms to public services. When selected, the Gemini reader receives the standalone question and selected literature. Follow-up resolution and safety checks run locally. The rewritten question can include context from earlier turns. The full transcript and saved collections stay local. Keep keys in the ignored `.env`. Search caches and indexes can contain research terms and paper text. Keep them out of shared releases.

### Browser history

[Browser storage](../evidence_agent/browser_chats.py) keeps completed conversations in local storage under the app's origin. Session storage tracks the active conversation for that tab. Reopening a chat sends its saved turns to the local Streamlit session for display and follow-up context. It does not run the search again. The app saves the original timing, answer and supporting citations. Jobs, internal drafts and Gemini consent are excluded. Deleting a chat leaves the independent search caches intact.

## Manual setup

The [launcher](../start.py) handles these steps for a typical installation. For manual control, start Ollama and run the following from the repository root.

```bash
uv sync --locked
cp -n .env.example .env
ollama pull qwen3:4b
ollama pull qwen3.5:4b-q4_K_M
ollama pull gemma4:12b
uv run --locked hf download cross-encoder/nli-deberta-v3-small \
  config.json model.safetensors tokenizer.json tokenizer_config.json spm.model special_tokens_map.json \
  --revision fa2804872c3b4bd748f38c0185cc85775361e735 \
  --local-dir artifacts/models/nli-deberta-v3-small
```

Set `NCBI_EMAIL` in `.env`, then run `uv run --locked streamlit run app.py`. If the safety check is unavailable, confirm that `ollama list` can reach the local server and shows `qwen3:4b`. The model IDs on the test Mac were `359d7dd4bcda` for Qwen3, `d8b0f5e9760c` for Qwen3.5 and `6114515d63c1` for Gemma. Ollama tags can change over time.

## Verification and local collections

Run from the project root after setup. The default suite runs without paper caches, downloaded model weights or API keys. Live checks require their models and local artifacts.

```bash
uv run --locked pytest -q
HEALTH_EVIDENCE_LIVE_TESTS=1 uv run --locked pytest tests/test_safety_model.py -q
```

To build a small collection, run the following commands and select **Saved collection**. Use a separate workspace if you already maintain a local index.

```bash
uv run --locked python -m evidence_agent ingest --query 'walking AND blood pressure AND hasabstract[text]' --limit 30
uv run --locked python -m evidence_agent index --records data/cache/pubmed/records.jsonl --index-dir artifacts/retrieval-public
```

The optional [PMC library](../evidence_agent/pmc_library.py) records licenses and article IDs. Its page target is estimated from word count. The [Wikipedia catalog](../evidence_agent/wiki_terms.py) provides terminology and paper links. It does not supply answer evidence.

```bash
uv run --locked python -m evidence_agent.pmc_library --pages 10000
uv run --locked python -m evidence_agent.wiki_terms
```

The [48-question audit JSON](../audits/everyday-reliability/gemini-selection.json) includes source hashes, shortlists, visible replies, grades, changed title queries and request fingerprints. The [historical metrics](benchmark-metrics.json) preserve earlier aggregate results. Some older reports refer to private working directories or ignored local artifacts. Exact regeneration of those runs requires the original snapshots and model versions. A new live request can produce a different answer.
