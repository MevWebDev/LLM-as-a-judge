# Where Do Frontier LLM Judges Fail and Disagree? An Empirical Audit of Generative Evaluators on RewardBench 2

Replication package and LaTeX preprint for:

> **Szymon Grysiewicz** (2026). *Where Do Frontier LLM Judges Fail and Disagree? An Empirical Audit of Generative Evaluators on RewardBench 2.* WSB Merito University, Gdańsk, Poland (Master's in Computer Science — Research Methodology Preprint).

- **Preprint PDF:** [`paper.pdf`](paper.pdf) (4 pages, 2-column LaTeX)
- **Repository:** <https://github.com/MevWebDev/LLM-as-a-judge>

## Key Findings

Across all **1,865 curated items** of RewardBench 2 (`allenai/reward-bench-2`, revision `7ff08853`) and per-item logs for **14 generative LLM judges** (Anthropic, OpenAI, Google) plus **9 top scalar reward models** (`allenai/reward-bench-2-results`, revision `b19c7033`):

1. **Universal Precise IF collapse:** Even the top generative judge, **Claude Opus 4** (macro score `0.765`, 95% CI `[0.745, 0.785]`), drops 47.6 pp from Safety (`0.895`) to Precise IF (`0.419`) and trails the top 8B scalar RM, **Skywork-V2-Llama-3.1-8B** (`0.841`, Δ = `-0.076`, Holm-adjusted *p* = `0.002`).
2. **Low inter-judge reliability & shared blind spots:** Krippendorff's α is `0.242` across all 14 generative judges (`0.114` on Precise IF). The top three frontier judges from distinct providers (Claude Opus 4, GPT-4.1, Gemini 2.5 Pro preview) fail simultaneously on **45.6% (73/160)** of Precise IF items and **21.3% (39/183)** of Math items.
3. **Scale-stratified verbosity bias:** Domain-controlled pooled fractional logistic regression confirms significant length bias overall (OR = `1.232`, 95% CI `[1.170, 1.298]`, *p* < `0.001`), driven by lightweight/older judges (GPT-4.1 nano `+15.3 pp`, Gemini 1.5 Flash-8B `+15.1 pp`) while nearly vanishing in raw accuracy for frontier models (Claude Opus 4 `+0.2 pp`, GPT-4.1 `+1.4 pp`).
4. **Weak/inconsistent self-preference:** Provider difference-in-differences and domain-/length-adjusted regressions show no uniform self-enhancement across families.
5. **Archival hygiene findings:** Per-item JSONs exhibit a 10-row ID offset on rows 0–9 (verified 100% aligned by row position on response strings) and reflect the pre-June 2, 2025 prompting setting (`f812af73^`) for 9 of 14 generative judges.

## Repository Structure

```text
.
├── paper.tex                      # 4-page 2-column LaTeX source
├── references.bib                 # Verified BibTeX references
├── paper.pdf                      # Compiled 4-page preprint
├── scripts/
│   ├── download_data.py           # Downloads pinned HF datasets & verifies SHA-256
│   ├── ties_score.py              # Re-implementation of official June 2025 Ties scoring
│   ├── analyze.py                 # Full statistical audit (seed=42, 10,000 bootstraps)
│   └── figures.py                 # Generates Figs. 1–3 (PDF + PNG)
├── results/
│   ├── analysis_summary.json      # Machine-readable statistical results
│   ├── analysis_report.md         # Complete Markdown tables (all 23 models)
│   ├── per_item_scores.csv        # Reconstructed per-item scores (1,865 × 23)
│   ├── item_lengths.csv           # Character/word lengths for non-Ties items
│   └── data_manifest.json         # Pinned HF commit hashes & SHA-256 checksums
├── figures/
│   ├── fig1_domain_heatmap.{pdf,png}
│   ├── fig2_interjudge_agreement.{pdf,png}
│   └── fig3_verbosity_bias.{pdf,png}
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Reproducing the Analysis and PDF

No API keys are required. All raw data are downloaded directly from public HuggingFace repositories at pinned commits.

```bash
# 1. Clone the repository
git clone https://github.com/MevWebDev/LLM-as-a-judge.git
cd LLM-as-a-judge

# 2. Set up Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Download pinned RewardBench 2 data (~400 MB) and verify SHA-256 checksums
python scripts/download_data.py

# 4. Run the statistical audit (outputs results/)
python scripts/analyze.py

# 5. Regenerate all figures (outputs figures/)
python scripts/figures.py

# 6. Compile the 4-page LaTeX preprint (using tectonic or pdflatex + bibtex)
tectonic paper.tex
```

## License & Citation

Code and manuscript text are released under the [MIT License](LICENSE). Underlying RewardBench 2 dataset artifacts are licensed under ODC-BY by AllenAI (see `Malik et al., 2025`). If you use this audit or replication package, please cite via [`CITATION.cff`](CITATION.cff).
