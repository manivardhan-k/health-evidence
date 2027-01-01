# Evaluation data

The [48-question comparison](../docs/answers.md) shows the answers and grades from an earlier Gemini evaluation. Its [JSON record](everyday-reliability/gemini-selection.json) includes the search inputs, reviewer scores and study selections. These are historical measurements. The current app uses the local reader by default.

The other files are inputs to the research scripts. The grading keys support the writer studies. The [rubric](astra-grading-rubric.md), [12 development answers](writer-verifier-12-answers.md) and selected records in `results/` support the offline comparison viewer.

After installing the project dependencies, build the viewer locally with `uv run --locked python -m scripts.compare_chat_answers` and open `audits/answers-by-test.html`. The generated page stays on your machine.
