# Week 4 - LLM Fundamentals Assessment

A reproducible Python project covering the four tasks in the Week 4 assessment. LLM experiments use **local Ollama**; no OpenAI API key is required.

## Requirements
- Python 3.10+
- Ollama installed and running
- Model pulled locally: `ollama pull llama3.1`

## Setup (Windows PowerShell)
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull llama3.1
```
Ensure Ollama is running before executing Tasks 2 and 4.

## Run each task from the repository root
```powershell
python -m src.task1.models_tokens_cost
python -m src.task2.capabilities_limitations
python -m src.task3.transformer_concepts
python -m src.task4.prompt_engineering_toolkit
pytest -q
```

Task 2 asks for manual ratings (1-5). Task 3 downloads `bert-base-uncased` and `gpt2` from Hugging Face the first time; allow time and disk space. Tasks 2 and 4 make multiple local model calls, so runtime depends on hardware and model size.

## Outputs
Generated CSV, JSON, TXT and PNG files are saved under `reports/task1` through `reports/task4`. Generated reports are reproducible experiment outputs; review them before submission. Do not invent or manually inflate accuracy scores. Ollama results vary by model version and hardware.

## Task coverage
- Task 1: GPT/Claude/Llama/Gemini comparison, tiktoken counts for sentence/paragraph/page/JSON/Hindi, words-per-token, 8K/128K fit, and monthly hosted-API estimate.
- Task 2: summarisation, classification, extraction, translation, code generation, recent-event knowledge probe, fabricated-source hallucination comparison, middle-of-context retrieval, arithmetic, logic, safeguards.
- Task 3: NumPy scaled dot-product attention, two heads and output projection, sinusoidal positional encoding plot, BERT fill-mask and GPT-2 generation, encoder/decoder explanation.
- Task 4: 15-ticket golden set, three prompt files, accuracy evaluation at temperature 0, five word problems with/without step prompt, temperature/top-p experiment, five resume extractions and Pydantic validation.

## Important methodology notes
1. `tiktoken`'s `cl100k_base` is used as a consistent comparison tokenizer; it is not the native tokenizer for every model family.
2. Context-window values are model-specific and change over time. The comparison table includes representative documented examples; verify the official model page on the submission date.
3. The cost example uses an explicitly illustrative hosted GPT-4.1-mini rate of $0.40 input / $1.60 output per million tokens. This is a comparison exercise only. Local Ollama inference has no per-token API bill, but has hardware, electricity and maintenance costs.
4. Task 2 recent-event test is intentionally performed without browsing to demonstrate why a model's training cutoff and lack of live retrieval matter. Record the exact response and date.
5. Task 4 uses deterministic temperature 0 for classification. Accuracy is calculated from actual model outputs, not copied from the sample expected percentages in the assessment PDF.
6. Review generated output files and add brief observations to your submission. A passing script alone does not prove model quality.

## Model-family sources
- OpenAI GPT-4.1: https://developers.openai.com/api/docs/models/gpt-4.1
- Anthropic context windows: https://platform.claude.com/docs/en/build-with-claude/context-windows
- Meta Llama 4: https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Google Gemini models: https://ai.google.dev/gemini-api/docs/models
- Ollama Python library: https://github.com/ollama/ollama-python

## GitHub hygiene
Never commit `.env`, keys, local virtual environments, downloaded model weights or private data. Commit source code, prompt templates, README and reviewed reports only.
