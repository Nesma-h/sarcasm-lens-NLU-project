# NLU_PR: Arabic Sarcasm Detection (ArSarcasm-v2)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nesma-h-sarcasm-lens-nlu-project-app-oqrwsa.streamlit.app/)

**Live demo:** https://nesma-h-sarcasm-lens-nlu-project-app-oqrwsa.streamlit.app/

**MARBERTv2 model:** https://huggingface.co/nes-ma/sarcasm-marbertv2

Dataset: ArSarcasm-v2 (github.com/iabufarha/ArSarcasm-v2, HF: arbml/ArSarcasm_v2).
Citation: copy the official BibTeX from the dataset GitHub repo (WANLP 2021 shared task overview).

Primary metric: F1 of the sarcastic class (+ precision, recall, confusion matrix).

## Notebooks (run in this order)
| # | Notebook | Where | Output |
|---|---|---|---|
| 00 | 00_setup_and_download | laptop | data/raw/train.csv, test.csv |
| 01 | 01_eda | laptop | results/eda_*.png |
| 02 | 02_preprocessing | laptop | data/processed/train.csv, val.csv, test.csv |
| 03 | 03_baselines (Dummy, BiLSTM + TF-IDF) | laptop (GPU optional) | results/baseline_*.csv, test_predictions_baselines.csv |
| 04 | 04_marbertv2_colab | Google Colab (GPU) | marbertv2_test_predictions.csv (copy to results/) |
| 05 | 05_results_and_error_analysis | laptop | results/final_results.csv, error_by_dialect.csv |
| 06 | 06_report_outline | - | report structure |

## Streamlit app (Sarcasm Lens)
1. Run notebook 03 (it now saves `models/bilstm/`) and notebook 04 on Colab (it now downloads `marbert_final.zip`; unzip into `models/marbert/`).
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

The Results and Test tweets tabs only need the CSVs in `results/`. The Check a tweet tab needs the saved models.
To deploy on Streamlit Cloud, push MARBERTv2 to the Hugging Face Hub and set `MARBERT_PATH` in the app secrets to its repo id.
