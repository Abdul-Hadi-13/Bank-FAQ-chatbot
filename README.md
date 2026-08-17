# SmartBank FAQ Chatbot

A friendly banking FAQ chatbot built with **Streamlit**, **NLTK**, and **scikit-learn**.

## Features

- 64+ banking FAQs across accounts, cards, transfers, loans, ATM, security & more
- Text cleaning with NLTK (tokenize + lemmatize)
- TF-IDF + cosine similarity matching
- Creative dark chat UI (no technical scores shown)
- Quick-ask suggestion buttons

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

1. Push this folder to a GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Select the repo → main file `app.py`
4. Deploy

## Project structure

```
app.py            # Main Streamlit app
faqs.json         # FAQ dataset
requirements.txt  # Dependencies
```
