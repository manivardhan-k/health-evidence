# Health Evidence

Ask a general health question, read a short answer and open the excerpt behind it. This local retrieval-augmented generation (RAG) app searches PubMed, ranks studies, checks the result against the question and can use MedlinePlus for background.

[Run locally](#run-locally) · [Architecture](docs/architecture.md) · [Experiment log](docs/experiments.md) · [48 paired answers](docs/answers.md)

**Research prototype.** The app can cite a real study and still misinterpret it. Check the study before relying on a finding. This project has no clinical validation and should not guide diagnosis or treatment.

![A local answer with a numbered PubMed citation, expandable Sources and response time](docs/health-evidence.png)

This [walking example](https://pubmed.ncbi.nlm.nih.gov/11493045/) came from a live search with the default local reader. The time includes search, model loading and review. Answers can take several minutes.

## One question, two very different studies

**Does reading on a tablet before bed make it harder to fall asleep than reading a paper book?**

The first search found a study about [unrestricted tablet use and bedtime](https://pubmed.ncbi.nlm.nih.gov/29845764/). The answer compared the clock times at which people fell asleep. Someone who chooses a later bedtime can fall asleep later without taking any longer to fall asleep.

The revised search found a [randomized crossover trial of 16 students](https://pubmed.ncbi.nlm.nih.gov/27448477/) that compared reading on an iPad and reading a book. The trial reported no clear difference in how long participants took to fall asleep. The paper went from **absent from the candidate pool to first on the shortlist**.

The fix applies to comparisons across topics. When a title names the main topic and a distinguishing term for the alternative, the search can look for the outcome in the abstract. This keeps the original title search and adds no extra request. [See the exact replies and reviewer notes](docs/answers.md#k08).

## How it works

```mermaid
flowchart TD
    Q[Streamlit question] --> R{Local routing and context}
    R -->|Needs clarification or outside scope| S[Respond without a research claim]
    R -->|Live search| P[Plan PubMed queries and merge results]
    P --> A{Question and mode}
    A -->|Everyday| B[Rank whole studies]
    B --> C[Local Gemma reader or opt-in Gemini]
    A -->|Detailed or evidence-first| D[Retrieve and rerank passages]
    R -->|Saved collection| D
    D --> E[Check cited claims or review exact quotes]
    C --> F[Display a cited result or an evidence gap]
    E --> F
```

The key design decision was to separate **finding a relevant study**, **choosing the result** and **explaining what it means**. Each stage can fail independently. The app retains source links, excerpts and search details so a reader can inspect the evidence.

| Path | What the reader sees | How it answers |
| --- | --- | --- |
| Everyday live chat, default | Up to 10 ranked study excerpts | Gemma 4 12B reads a selected abstract, drafts and reviews a finding. It can try a backup paper. |
| Gemini research test | Up to 15 numbered abstracts | Gemini 3.5 Flash-Lite selects one result by number. A separate call explains it using that paper. The app supplies the citation. |
| Detailed questions and saved collections | Ranked passages, normally eight per draft | Qwen drafts cited claims. DeBERTa and comparison checks assess support. LangGraph coordinates retrieval and recovery. |
| Evidence-first experiment | Original study sentences | A local selector and reviewer check quotes against the question. The app can withhold an answer. |

[Architecture and source map](docs/architecture.md) covers the routes, model choices, search budget, fallback behavior and data boundaries.

## Results from an earlier retrieval experiment

**Gemini research mode · 48 previously used questions · two masked AI reviewers.** The comparison tested a change to title searches. It predates the current writer, browser history and follow-up changes. Both reviewers credited one additional useful answer. They agreed on every misleading answer. Ranges show their separate counts. Fully useful answers are included in the useful total.

| Measure | Before | With the revised search |
| --- | ---: | ---: |
| Useful, including a limited but helpful direction | 29–30 | **30–31** |
| Fully useful | 10–11 | **11–12** |
| Partial, below the useful threshold | 6–7 | 6–7 |
| Misleading or unsupported | 3 | **2** |
| No study answer | 9 | 9 |

Five shortlists changed and three answers changed. The [sitting-time comparison](docs/answers.md#j20) became more relevant. The [flossing answer](docs/answers.md#j07) lost some context. The [cooling-vest answer](docs/answers.md#k23) already used the correct study before this change.

The paired test reused saved searches, reran the five changed searches on PubMed for both versions, and reused identical Gemini inputs to isolate the effect of selection. Four fresh end-to-end chats reproduced the tablet and vest replies for both versions. Three earlier search failures used successful retry snapshots. **These scores describe a development comparison.** They do not estimate the default local reader’s accuracy, service availability or performance on new questions.

[All answers and grades](docs/answers.md) · [Machine-readable results and fingerprints](audits/everyday-reliability/gemini-selection.json)

## What I learned

- **Retrieval recall and answer quality can move in opposite directions.** On an earlier live benchmark, the app found six of six designated trials, up from one. Incorrect or unsupported answers also rose from two to four. [Retrieval experiment](docs/experiments.md#5-moving-to-live-pubmed)
- **Training metrics can hide a dangerous trade-off.** Fine-tuning the citation checker improved macro-F1 from 0.461 to 0.585 on a SciFact split. False support rose from 1 to 40 of 223 negative pairs. I kept the original weights. [Calibration study](docs/experiments.md#2-teaching-models-to-verify-and-write)
- **A perfect development score did not transfer.** The writer and verifier reached 12/12 complete answers on familiar questions. Both versions scored 5/12 on the next set. [Fresh comparison](docs/experiments.md#3-from-supported-text-to-visible-answers)

The [experiment log](docs/experiments.md) also covers neural network baselines, transformer fine-tuning, local versus hosted models, query generation, reranking, exact quotations, citation checks, latency and discarded designs.

## Why the local reader is the default

In [two earlier 24-question tests](docs/experiments.md#7-hosted-models-and-the-local-default), Gemini 3.5 Flash-Lite was faster and gave three more useful answers on each set. It also made more serious errors on each set. The app starts with local inference and offers Gemini for public research questions.

## Run locally

I verified a clean installation on an Apple M2 Pro with 16 GB of RAM, Python 3.12 and Ollama 0.34.4. Allow about **20 GB of free disk space** on a comparable Mac. The pinned Mac packages target Apple silicon. The default PubMed + MedlinePlus chatbot needs internet access and a contact email. API keys are optional. On Windows, start with [Windows with WSL2](#windows-with-wsl2).

### Start the chatbot from a fresh clone

1. Install Git, uv and Ollama. [Git](https://git-scm.com/downloads) · [uv](https://docs.astral.sh/uv/getting-started/installation/) · [Ollama](https://ollama.com/download)
2. Open Ollama on macOS and keep it running. On Linux, check `ollama list`. If it cannot connect, start `ollama serve` in a separate terminal and leave it running.
3. Authenticate Git with an account that has access to the private repository, then clone and launch it. [GitHub authentication](https://docs.github.com/en/get-started/git-basics/caching-your-github-credentials-in-git)

   ```bash
   git clone https://github.com/manivardhan-k/health-evidence.git
   cd health-evidence
   uv run --locked start.py
   ```

4. Enter your contact email when prompted. The launcher saves it as `NCBI_EMAIL` in the ignored `.env` file. uv prepares Python 3.12 and the locked dependencies. The launcher downloads missing models. The three default Ollama models total about 14 GB, and retrieval models can download on the first question. [Manual setup](docs/architecture.md#manual-setup)
5. Open the local app at [127.0.0.1:8501](http://127.0.0.1:8501). Try **Can regular walking help lower blood pressure in adults?**, then expand **Sources**. A reply can take a few minutes depending on the laptop.

For later launches, start Ollama and rerun `uv run --locked start.py` from `health-evidence`. It reuses the installed models and saved settings. Press **Ctrl+C** in the app terminal to stop Streamlit.

### Windows with WSL2

Use WSL2 because the app relies on Unix file locking. Install and run both the app and Ollama inside the same Ubuntu distribution so the chatbot can reach Ollama on `127.0.0.1:11434`. The end-to-end test was on macOS. The Windows steps follow Microsoft's WSL2 setup.

1. Run `wsl --install -d Ubuntu` in an administrator PowerShell window if you need to install Ubuntu. Restart Windows, open Ubuntu and finish creating your Linux user. For an existing installation, check that Ubuntu shows version **2** in `wsl --list --verbose`. [Install or upgrade WSL](https://learn.microsoft.com/en-us/windows/wsl/install)
2. In the **Ubuntu terminal**, run `sudo apt update` and `sudo apt install git curl`. Install uv and Ollama in Ubuntu using their Linux instructions. Reopen the terminal so `uv` is on your `PATH`. [uv installation](https://docs.astral.sh/uv/getting-started/installation/) · [Ollama for Linux](https://docs.ollama.com/linux)
3. In Ubuntu, run `cd ~`, then follow the [clone and chatbot launch steps above](#start-the-chatbot-from-a-fresh-clone). If Ollama needs to be started manually, run `ollama serve` in a separate Ubuntu terminal. Once Streamlit starts, open [127.0.0.1:8501](http://127.0.0.1:8501) in your Windows browser. [WSL browser access](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost)

Allow extra space for Ubuntu and its packages. WSL2 defaults to half of the laptop's RAM, which can leave the default Gemma 12B model short of memory even on a 16 GB laptop. If Ollama reports insufficient memory, check the [WSL2 memory setting](https://learn.microsoft.com/en-us/windows/wsl/wsl-config#configuration-settings-for-wslconfig).

### Chat history and research settings

Live search sends terms to external services. Leave personal details out. **Settings → Research settings** contains the paper limit and study quote mode. Optional collections appear after indexing. [Build a local collection](docs/architecture.md#verification-and-local-collections)

Completed conversations are saved in this browser profile. **History** reopens one with its original answers and citations. **New chat** starts a separate conversation. To remove a conversation, open it and choose **History → Delete this chat → Permanently delete**. Anyone with access to that browser profile can read the chats. Clearing site data removes them.

### Optional Gemini comparison

For public, synthetic research questions only. Keep Ollama running. Add `GEMINI_API_KEY` to the ignored `.env` file, start a session with the flag below and select **Settings → Use Gemini 3.5 Flash-Lite**. The option applies to eligible everyday questions, examples, follow-ups and retries while selected. A local model resolves follow-ups before search. The rewritten question can contain details from earlier turns. MedlinePlus summaries stay local. New and reopened chats start with Gemini off.

```bash
ENABLE_GEMINI_RESEARCH=1 uv run --locked streamlit run app.py --server.address 127.0.0.1
```

This sends the question and selected public literature to Google. Check the [data terms](https://ai.google.dev/gemini-api/terms), [pricing](https://ai.google.dev/gemini-api/docs/pricing) and your billing settings first. The hosted model and its availability can change. A key alone does not turn it on.

### Tests and reproducibility

```bash
uv run --locked pytest -q
```

The offline suite exercises routing, retrieval, evidence matching, model contracts and presentation. Tests that depend on local models or saved runs are opt-in. See [verification and local collections](docs/architecture.md#verification-and-local-collections) for prerequisites. The [evaluation files](audits/README.md) can be read without setup. Credentials, model weights, paper caches and local indexes stay outside the repository.

## Limitations

- **Indirect evidence.** In the earlier Gemini test, both flagged replies came from six answers labeled indirect. One changed phone use before bedtime to use in bed. Another claimed appetite was assessed only generally despite measurements between meals. [Phone example](docs/answers.md#j12) · [Coffee example](docs/answers.md#j18)
- **Wording sensitivity.** Rephrasing the cooling-vest question triggered an unnecessary clarification before any search. A reworded tablet question produced a more specific claim than its cited abstract established.
- **Coverage.** An everyday reply usually represents one study. Study design, population, timing and conflicting evidence can change the interpretation. Nine of the 48 evaluation questions received no study answer.
- **Evaluation.** The sets are small, synthetic and repeatedly used. The reviewers are AI systems. Citation matching and passing software tests cannot establish medical accuracy.
