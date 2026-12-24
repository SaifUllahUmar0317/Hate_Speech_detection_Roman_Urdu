# 🛡️ Roman Urdu Hate Speech Detection

A machine learning classifier that labels Roman Urdu comments (Urdu written in English script) as **Normal** or **Hate Speech**, with a Streamlit web app for real-time predictions.

**[Live demo](https://hatespeechrecognition.streamlit.app/)**

| Normal comment | Hate speech comment |
|---|---|
| ![Safe result](images/demo_normal.png) | ![Hate speech result](images/demo_hate.png) |

## Features

- Single comment analysis with confidence score and highlighted indicator words
- Batch processing from a CSV file (column `text`) or pasted lines
- Chat simulator
- Session analytics dashboard

## Dataset

Comments were collected from YouTube (Geo News, ARY News), public Facebook pages and the [Hate Speech Roman Urdu (HS-RU-20)](https://www.kaggle.com/datasets/drkhurramshahzad/hate-speech-roman-urdu) dataset on Kaggle.

| Class | Count | Share |
|---|---|---|
| Normal (0) | 5,276 | 50.99% |
| Hate Speech (1) | 5,071 | 49.01% |
| **Total** | **10,347** | **100%** |

These counts are before cleaning. Removing duplicates and empty rows leaves 8,856 comments, split 80/20 (stratified) into 7,084 training and 1,772 test samples.

![Label distribution and text length](images/eda.png)

## Method

1. **Cleaning:** remove duplicates and nulls, lowercase, strip URLs, punctuation, numbers and emojis
2. **Normalization:** unify spelling variants (e.g. `boht`, `bohut`, `bhut` → `bohot`)
3. **Stopword removal:** custom Roman Urdu list
4. **Features:** TF-IDF with 1–3 grams (`min_df=2`, `max_df=0.95`, `sublinear_tf=True`), 11,928 features
5. **Tuning:** `RandomizedSearchCV` with stratified 5-fold cross-validation

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 | Train time (s) |
|---|---|---|---|---|---|---|---|
| KNN | 0.6185 | 0.9180 | 0.0630 | 0.1175 | 0.583 | 0.0483 | 25.96 |
| **Naive Bayes** | **0.8640** | **0.8059** | **0.8745** | **0.8388** | **0.940** | **0.8157** | **0.16** |
| Decision Tree | 0.7692 | 0.7230 | 0.6970 | 0.7097 | 0.758 | 0.7000 | 39.54 |
| Random Forest | 0.8200 | 0.7689 | 0.7936 | 0.7811 | 0.890 | 0.7615 | 81.22 |
| SVM | 0.8691 | 0.8066 | 0.8898 | 0.8462 | 0.940 | 0.8232 | 982.28 |

**Selected model: Multinomial Naive Bayes.** SVM scored highest, but Naive Bayes is within 0.01 F1 of it and trains far faster. Training times vary between machines and runs.

![ROC curves](images/roc_curves.png)

![Training time comparison](images/training_time.png)

![Confusion matrix for Naive Bayes](images/confusion_matrix.png)

## Getting Started

```bash
git clone https://github.com/SaifUllahUmar0317/Hate_Speech_detection_Roman_Urdu.git
cd Hate_Speech_detection_Roman_Urdu
pip install -r requirements.txt
```

To train the models, place `dataset.csv` (text and label columns) in the project folder and run all cells in `main.ipynb` (Jupyter or Colab). SVM training takes about 16 minutes. This saves the `.pkl` files the app needs.

```bash
streamlit run app.py
```

## Project Structure

```
├── main.ipynb          # Preprocessing, training, evaluation
├── app.py              # Streamlit web app
├── requirements.txt
├── images/             # README images
└── README.md
```

## Limitations

- The dataset is limited to a few thousand comments
- Roman Urdu spelling is not standardized, so new slang may be missed
- Sarcasm and humour may be misclassified
- Mixed Urdu and English text can confuse TF-IDF features

## Future Work

- Collect a larger dataset
- Try deep learning models (LSTM, Urdu-BERT)
- Add a FastAPI endpoint
- Support more labels (hate, offensive, neutral)
- Use emoji and sentiment signals

## Authors

- Izza Mustafa Jadoon
- Saifullah Umar
- Ayesha Mazhar Awan

## References

1. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011
2. Shahzad, K. (2020). *Hate Speech Roman Urdu (HS-RU-20)*, Kaggle
3. Raza, A. (2019). *Roman Urdu Dataset for Hate Speech Detection*, GitHub
