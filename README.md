# Do LLM Worldviews Match Human Ones?

DSSB Capstone Project 2026, Constructor University.
Authors: Syed Tamjeed Ur Rahman (Matr. No. 30009221, Tsyed@constructor.university) and
Syed Arshan Nehad (Matr. No. 30009110, Asyed@constructor.university).
Code and data for the report comparing the LLM filter bubble model
(Lorenz & Gunes) with World Values Survey value structure.

## Contents

| Path | What it is |
| --- | --- |
| `analysis.py` | The full analysis |
| `data/wvs_statements_sheet.csv` | The 100 statements with WVS question, answer scale, label and WVS PC1 (authors' public sheet) |
| `data/runs/` | Final state of all 122 published model runs (JSON) |
| `data/runs_manifest.json` | Settings of every run (memory M, openmindedness, posting condition) |
| `output/` | Results produced by `analysis.py` |

## Sources (accessed 8 December 2026)

- Statement sheet: https://docs.google.com/spreadsheets/d/e/2PACX-1vTy7URowqvqpj1K4LfuwLgaNUTsxKOute6D6OSJbTY9C9DSz8eDbeib9mqwE83BltlVamscY3WsKK2V/pubhtml?gid=0&single=true
- Model runs: https://janlorenz.github.io/filter_bubbles_llm/ (files behind the network explorer)

## How to run

Requires Python 3.10+ with pandas, numpy, scipy, scikit-learn, matplotlib.

```
pip install -r requirements.txt
python analysis.py
```

Optional: with the World Values Survey Wave 7 CSV (free download after
registration at worldvaluessurvey.org) the script also compares LLM
adoption with real human agreement rates and countries:

```
python analysis.py path/to/WVS_Cross-National_Wave_7_csv.csv
```

Runs in under a minute. Results are written to `output/`.
