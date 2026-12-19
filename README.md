# cat_text

Code for Y. Jo, H. Chu, and S. Lee, "Integrating Open-Ended Answers into Bayesian Adaptive Surveys Through Marginal-Likelihood Fine-Tuning," submitted to *IEEE Access*.

`cat_text` turns an open-ended answer into a normal prior for the latent trait with a locally installed language model and passes it to an unchanged adaptive survey engine. The main model is fine-tuned on the marginal likelihood of the closed-ended responses, so it needs no labels. The repository holds no survey responses or texts.

## Setup

- Python 3.10+, `pip install -r requirements.txt`, then `python3 -m pytest tests`.
- Adaptive engine: `cat_engine` released with Jo *et al.*, *IEEE Access*, 2026 (doi: 10.1109/ACCESS.2026.3758285), placed at `../cat_engine_release` or given by `CAT_ENGINE_DIR`.
- Language model: `intfloat/multilingual-e5-small` in `models/multilingual-e5-small`.
- Data (public, not included):
  - E1: National Pollution Source Survey questionnaire data, Korean Public Data Portal (data.go.kr) → `data/e1/*.csv`
  - E2: hotel reviews of Li, Ott and Cardie (EMNLP 2013), English redistribution https://github.com/jniimi/tripadvisor_dataset → `data/e2/data.pkl`
  - E3: wave 1 of Wijngaards *et al.*, *PLoS ONE* 14(12): e0226408, 2019 (supporting information) → `data/e3/Job satisfaction data wave 1.csv`
  - Projection: GRM parameters from the FEVS 2024 public release, included in `data/fevs2024_grm_20units.jsonl`

Texts, embeddings and per-respondent predictions are written to `~/gwork`; `results/` holds aggregates only.

## Scripts

Run from the repository root. Options are environment variables; long jobs stop after `BUDGET` seconds and resume when run again.

| Step | Scripts | Paper |
|---|---|---|
| E2 | `g_e2_prep.py`, `g_e2_encode.py`, `g_e2_run.py` (`ENC=char\|e5\|ft`, `MODE=curve`) | Table 3, Fig. 2 |
| E1 | `g_e1_prep.py`, `g_e1_run.py` (`ENC=char\|multilingual-e5-small\|ft-multilingual-e5-small`), `g_e1_curve.py` | Table 3, Suppl. S2 |
| Main model | `g_rev3_ml.py` (`DATA=e2\|e1`, `SEED`) | Tables 3–5 |
| Withheld items | `g_rev2_run.py` (`DATA`, `ENC`, `PRIOR`), `g_rev2_report.py`, `g_rev3_report.py`, `g_rev4_tables.py` | Tables 3–4, Section V-C |
| Fixed lengths | `g_rev5_fixed.py`, `g_rev5_fixed_ci.py` | Table 5, Fig. 3 |
| E3 | `g_e3_run.py` (`STAGE=prep\|base\|ml\|collect\|foldcheck`), `g_e3_eval.py` (`PRIOR`), `g_e3_report.py` | Tables 3–4, Fig. 4 |
| Projection | `g_rev6_multidomain.py` (`UNIT=0..19`, then `AGG=1`), `g_rev6_tables.py` | Table 6, Fig. 5 |

## License

PolyForm Noncommercial License 1.0.0 (`LICENSE`).
