# Experiment log

[Overview](../README.md) · [Architecture](architecture.md) · [48 paired answers](answers.md) · [Evaluation data](../audits/README.md)

The central engineering question was where a correct result disappears or changes on its way from a paper to the screen. The experiments below follow that path. Each row describes its own sample. Many samples were reused during development. Adding their scores together would double-count questions and mix grading rules.

**How to read the numbers.** Retrieval recall measures how many labeled passages were found. A finding is one requested result, sometimes one of several in a question. A complete answer covers all required findings. A control tests behavior such as declining an unsupported comparison. Later everyday evaluations distinguish fully useful, useful direction, partial, misleading and no answer. A withheld claim earns no useful credit.

## 1. Finding the right evidence

[Historical metrics and input hashes](benchmark-metrics.json) · [Encoder training](../evidence_agent/retrieval_study.py) · [Reranker training](../evidence_agent/reranker_study.py) · [Filter benchmark](../evidence_agent/filter_benchmark.py)

| Experiment | What happened | Decision |
| --- | --- | --- |
| Pretrained PubMedBERT versus last-block training on title pairs and expert examples | Validation selected title pairs. On 17 test questions vector recall at five went from 31.5% to 31.2%. Hybrid pool recall rose from 87.4% to 90.7%. Reranked recall at five stayed 49.6%. | Extra matches in the pool did not reach the top five. |
| Train the MiniLM cross-encoder | Pretrained and trained recall matched at five, eight and ten results, respectively 49.6%, 57.8% and 61.2%. | Keep the pretrained ranker. |
| MiniLM versus PubMedBERT, TF-IDF versus BM25, candidate depths 20, 60 and 100 | On 1,628 abstracts and 5,474 passages, PubMedBERT with TF-IDF at 60 recovered 90.7% of known matches. BM25 at 60 recovered 91.7%. Known matches accounted for 5.9% and 6.2% of returned passages. | The first filter favors coverage. Unlabeled passages can be relevant, so known-match share cannot establish precision. |
| Rank fusion, title inclusion, trained versus pretrained reranking, MedCPT and paper diversity | On the BM25 pool, limiting the title-aware ranker to two passages per paper raised known-match share at five from 43.5% to 48.2% while recall fell from 48.9% to 46.2%. | Keep both metrics. The validation winner did not maximize test recall. |
| [Topic transfer and full text](../evidence_agent/topic_benchmark.py) | On 20 questions, the abstract and enriched indexes each contained 238 of 267 labeled excerpts. Their shortlists found 226 and 209, with 113 and 100 reaching the top ten. | More text can crowd out a result. Searching selected full papers helped on four targeted methods questions, 0/4 to 4/4. |
| Passage budget | Retrieval alone suggested 13–14 excerpts. Drafting with 6, 8, 10, 12 and 15 favored smaller contexts. Six and eight both completed 13/18 under the original-study rule. TF-IDF and BM25 each recovered 28/28 findings in a separate keyword replay. | Eight became the usual drafting budget. |

## 2. Teaching models to verify and write

| Experiment | Result and interpretation |
| --- | --- |
| [MLP, DistilBERT and DeBERTa](../evidence_agent/verifier_training.py) | On 397 SciFact pairs the models had macro-F1 of 0.444, 0.423 and 0.461. The MLP won validation but approved 74/223 negative pairs on held-out data. DistilBERT approved 66 and DeBERTa one. |
| Clinical fine-tuning and threshold calibration | Training the last encoder block and classifier on 609 SciFact and 30 clinical pairs raised macro-F1 to 0.585 but approved 40/223 negatives. A 0.95 cutoff reduced that to 3/223 and rejected some valid scope controls. Keep the original checkpoint. |
| Local writer size and adaptive context | Qwen3.5 9B recovered the most checked targets in the 16-question local comparison. Qwen3 4B was faster. On 11 other questions, fixed-eight Qwen, fixed-eight Gemini and adaptive Qwen each gave 9/17 plain-language findings plus four more in quotes. |
| Hosted Qwen4 pilot | Draft support improved from 7/8 to 8/8. The installed checker retained only 2/8 versus 5/8 with Qwen3. |
| Qwen3 LoRA pilot | Forty training questions. Unsupported main claims fell from 3/19 to 1/19 on the test run. Two off-topic statements appeared. Both writers retained 6/18 target findings after checking. |
| Expanded training and deployment | Training grew to 154 questions with disjoint paper splits. On 32 tests the base, first adapter and expanded adapter retained 20, 16 and 0 of 39 findings. The expanded Ollama export abstained 31 times and returned one invalid draft. Native MLX checks behaved differently. Neither adapter shipped. |

## 3. From supported text to visible answers

[Grading rubric](../audits/astra-grading-rubric.md) · [12 paired development answers](../audits/writer-verifier-12-answers.md)

- **Drafts versus excerpts.** The Stage 6 and expanded tests found 23/28 targets for both display modes. Excerpts gave 13/18 complete answers with zero material errors across 24 cases. Summaries gave 14/18 with two errors. On the later 56-question evaluation, 24/40 answerable saved questions and 5/8 live questions were complete. All eight saved controls passed.
- **Routing, scope and quote promotion.** Better standalone-question detection and quote handling raised visible development targets from 11 to 18 to 20 of 34. Holdout targets went from 11 to 12 to 14 of 18. Rule checks stopped a three-group result from being rewritten as pairwise comparisons. Remaining cases included list rejection, inconclusive results and change from baseline versus final level. Two abstention traces examined where evidence disappeared.
- **Independent reserve.** Across three revisions the blinded reserve yielded 6, 7 and 7 complete answers out of 15. The last run found a reference for all 15 but supported only 10/14 displayed claims.
- **Qualifier fixes.** Development improved from 5 to 9 to 12 complete answers out of 12. Fresh questions tied at 5/12 and 7/18 targets. This was the clearest warning against tuning to familiar examples.

## 4. Evidence-first and study identity

Each paired set below had 36 answerable questions and 12 controls unless indicated. The papers were available in fixed indexes. The rows are separate tests, not a cumulative learning curve.

| Change | Observed result |
| --- | --- |
| Exact quotes instead of rewriting | Complete 23 → 29. Correct controls 8 → 6. Four questions had material errors in each version. |
| Study identifiers and visit timing · Duration roles | Retained six supported cases and rejected 12 altered requests. On fresh questions targets went 56 → 57 of 67, complete stayed 29. |
| Stricter review · Neighboring passages | Strict review lost seven complete answers, 26 → 19. Neighboring context tied at 29 and lost a control. Both introduced wrong-study answers. |
| Report identity · Dose · Report matching | Study descriptions lost one complete answer. Dose checks prevented one error at 32 complete. Report matching tied on 45 successful pairs. Three failed baseline requests explained the apparent gain. |
| Study context · Intervention | Context withheld one wrong study at 33 complete. Intervention matching changed no answers at 29 complete. |
| Reviewer models · Transfer | Shorter Qwen3.5 4B instructions blocked 17/20 errors and kept 44/45 valid quotes. On fresh questions both completed 34. Controls improved 8 → 12, with 23 extra claims remaining. |
| Participant scope · Wider sections | Population parsing improved complete 27 → 28. Wider citations hurt, 29 → 24. |
| Paper-first selection · Selector swap · Routing | Paper matching tied at 28 complete and 12 correct controls. A selector swap proposed more control answers. Routing improved complete 23 → 25 and errors 2 → 0. |

## 5. Moving to live PubMed

- Query planning and reranking found 1 → 6 of six designated trials. Complete answers rose 5 → 9 of 20. Errors rose 2 → 4. The separate second verifier reduced complete answers to eight with the same four errors. It stays optional.
- Simplifying overlapping checks cut pair evaluations from 766 to 493. Complete answers rose 9 → 13 of 20 and covered targets 10 → 16 of 25. Errors stayed at four. All four controls passed.
- Everyday first turns improved 1 → 2 complete out of 12. Combining searches then raised selected references 5 → 8, cited references 2 → 6 and complete answers 2 → 6. One answer omitted a reversal, making five the more conservative score. Added methods context alone changed no replayed verdicts.

## 6. Everyday reliability and speed

These comparisons used sets of 24 questions. “Useful” includes a helpful direction where the rubric allowed it. The first rounds also used stricter grading. Repeat runs and paraphrases are diagnostic checks outside the denominator.

| Experiment | What changed |
| --- | --- |
| First masked test · Second | Useful answers rose 3 → 11 but errors rose 5 → 7. On a new set strict usefulness fell 8 → 6 as withholding increased. |
| Qwen versus Gemma · Fourth set · Retest | Gemma reduced errors 4 → 2 but useful answers fell 13 → 11. The next build improved 13 → 18, with 11 fully useful. Replaying the earlier set gave 15 useful and one error. |
| Fifth set · Titles versus excerpts | The revision slipped 12 → 11 useful. In a separate comparison excerpts beat title-only selection 12 to 7. |
| Title searches · Sixth set · Topic review | Requiring both concepts in titles found 36/71 reference papers versus 30 initially and 32 with only the exposure required. Reviewing copied topic terms improved useful 9 → 10 and errors 2 → 0. Paraphrases remained unstable. |
| Latency · CPU ranking | Median selection took 24 seconds on the sixth set. Two ranking cases took a median 2.38, 1.82 and 2.39 seconds with two, four and six CPU threads. Live standard chat caps threads at four. The ranker uses batches of eight. |
| [Safety](benchmark-metrics.json) | A historical 329-case suite went from four failures to none. Keeping household clarification in secondary routing avoids changing the primary classifier prompt. Control passes only cover those specific tests. |

## 7. Hosted models and the local default

- **Same evidence, four readers.** Gemini 3.5 Flash-Lite gave 15 useful answers in 4.34 seconds median reading time, Gemini 3.1 gave 14 in 2.05 seconds, single-pass Gemma gave eight in 51 seconds and the local multi-step app gave 12 in 44.37 seconds. Errors were 4, 5 and 1 for the two Gemini readers and the app respectively.
- Local review of Gemini blocked six of nine major issues but also nine of 29 useful drafts. Automatic editing raised useful answers 15 → 17 but introduced two new errors. Neither extra step shipped.
- **Seventh set.** Local versus Gemini gave 10 versus 13 useful, 2 versus 10 fully useful and 2 versus 3 errors. Median reader time was 47.21 versus 6.73 seconds. Gemini reused cached searches. Simulated outages confirmed local fallback on two cases.
- Shorter writer improved useful 11 → 14 on saved evidence. Fresh set J improved 10 → 11 with errors 6 → 0 but full credit fell 6 → 2. Codex comparison only improved seven of nine partials. Codex is absent from the app.
- Gemini retry reached 13 useful and eight fully useful, with three flags. Fidelity changes removed flags on one regraded comparison while reducing full credit 8 → 3. Displaying study titles restored full credit 3 → 6 with the same 17 useful answers on experimental selections.
- Fresh set K and scope review. The apparent 17 → 7 drop mixed different selectors, samples and three search failures. A denominator fix removed a misleading percentage. Methods-first prompts, extra checks, editing and study-first rewrites failed to preserve gains across sets.
- [Final matched comparison](answers.md). The baseline already included 15-paper Gemini selection and a timing instruction. The final comparison-aware title search improved one useful answer and removed one misleading reply across 48. No topic exceptions or additional model calls were added.
- Comparison with a catalog reader. The separate catalog reader can display checked measurements and excerpts with explicit gaps. Here all 39 selected sentences were genuine, yet two summaries were misleading. Hiding the question on six indirect cases lost the appetite outcome. A separate gap-label instruction on eight cases corrected one error and withheld the other but dropped two needed warnings. The search change stayed. The writer stayed unchanged.

Historical results refer to the build used for each experiment. The repository includes [selected evaluation data](../audits/README.md) and [aggregate metrics](benchmark-metrics.json).
