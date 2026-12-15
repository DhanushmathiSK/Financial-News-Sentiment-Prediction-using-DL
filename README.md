# Financial News Sentiment Prediction (RNN vs FinBERT)

Classifies finance tweets as Bearish, Bullish or Neutral.
Dataset: Hugging Face `zeroshot/twitter-financial-news-sentiment`
(9,543 train / 2,388 validation tweets, about 65% Neutral).

## Results (validation set)
| Model | Accuracy | Macro F1 |
|---|---|---|
| RNN | 0.761 | 0.682 |
| LSTM | 0.802 | 0.728 |
| GRU | 0.802 | 0.731 |
| FinBERT | 0.876 | 0.837 |

## Setup
Python 3.12 recommended.
```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
- EDA, preprocessing, RNN/LSTM/GRU and error analysis: `notebooks/01_eda_and_preprocessing.ipynb`
- FinBERT fine-tuning (Google Colab, T4 GPU): `notebooks/02_bert_finetuning.ipynb`
- Retrain a baseline: `python -m src.train --model gru`
- Classify text: `python -m src.predict "Goldman cuts $TSLA price target."`
- Classify a file: `python -m src.predict --file article.txt`
- Dashboard: `streamlit run app.py`

## Structure
- `src/preprocessing.py`: cleaning, tokenizing, encoding
- `src/model.py`: RNN/LSTM/GRU classifier
- `src/train.py`: training with early stopping
- `src/predict.py`: paragraph-level inference
- `app.py`: Streamlit app
- `models/`: trained weights, vocabulary, result tables
- `report/`: comparison report, manual test results, figures

## Notes
Early stopping and model choice used the validation set, so scores are slightly optimistic.
The app uses the GRU/LSTM/RNN baselines. FinBERT was trained on Colab and its weights are not included.
