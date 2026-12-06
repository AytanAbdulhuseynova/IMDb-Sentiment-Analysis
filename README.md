
# IMDb Sentiment Analysis

### Sentiment Classification of Movie Reviews Using Deep Learning

## Live Demo

Try the interactive web application:

[IMDb Sentiment Analysis – Live App](https://imdb-sentiment-analysis-gxf4z35e4dtrym2agmuh5m.streamlit.app/)

## Application Screenshots

### Home Page
![Home Page](images/home.png)

### Sentiment Analysis
![Analysis Window](images/analysis.png)

### Batch Analysis
![Batch Analysis](images/batch_analysis.png)

### Model Comparison
![Model Comparison](images/model_comparison.png)


## Project Overview

This project focuses on building deep learning models to classify IMDb movie reviews as Positive or Negative.

Three different models — GRU, LSTM, and BERT — are developed and evaluated. Their performance is compared to identify the most effective model for sentiment classification.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- NLTK
- Streamlit
- Matplotlib
- Seaborn

## Dataset

The project uses the IMDb Movie Reviews dataset, which contains 50,000 movie reviews:

- 25,000 positive reviews
- 25,000 negative reviews

The dataset is used to train and evaluate the sentiment classification models.

## Models

Three deep learning models are developed in this project:

1. **GRU (Gated Recurrent Unit)**
2. **LSTM (Long Short-Term Memory)**
3. **BERT (Bidirectional Encoder Representations from Transformers)**

GRU and LSTM are trained from scratch, while BERT uses a pre-trained model that is fine-tuned on the IMDb dataset.

## Model Performance

The performance of GRU, LSTM, and BERT models is evaluated and compared using accuracy, loss, precision, recall, and F1-score.

The comparison helps identify the most effective model for IMDb sentiment classification.


## Pre-trained BERT Model

The fine-tuned BERT model is available on Hugging Face.

[Download BERT Model](https://huggingface.co/AytanAbdulhuseynova/IMDb-Sentiment-Analysis)


## Project Structure

```text
IMDb-Sentiment-Analysis/
│
├── notebooks/
│   └── IMDb_Sentiment_Analysis.ipynb
│
├── sentiment_app/
│   ├── app.py
│   ├── cinema_photo.jpg
│   └── requirements.txt
│
├── bert_sentiment_model/
│   ├── special_tokens_map.json
│   ├── tokenizer_config.json
│   └── vocab.txt
│
├── images/
│
└── README.md
```

## How to Run the Application

1. Clone the repository:

   ```bash
   git clone https://github.com/AytanAbdulhuseynova/IMDb-Sentiment-Analysis.git
   ```

2. Navigate to the application folder:

   ```bash
   cd IMDb-Sentiment-Analysis/sentiment_app
   ```

3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the Streamlit app:

   ```bash
   streamlit run app.py
   ```

## Author

Created as a Data Science portfolio project.
