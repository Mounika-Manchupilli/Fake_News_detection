# 📰 Fake News Detection App

A **Machine Learning + Streamlit** project that predicts whether a news article is **Real** or **Fake**.  
This version uses a curated **Indian news dataset** covering **technology, politics, and sports**, and a **Logistic Regression** model with **TF-IDF** features for prediction.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Testing Examples](#testing-examples)
- [Notes](#notes)
- [Author](#author)

---

## Project Overview

Fake news is a serious problem that spreads misinformation quickly.  
This project uses **Natural Language Processing (NLP)** techniques to identify whether a news article is **real** or **fake**.  
It uses:

- **TF-IDF Vectorization** to convert text into numerical features.  
- **Logistic Regression** as a classifier with balanced weighting.  
- **Streamlit** for a simple web interface.

---

## Features

- Predicts **Fake** or **Real** news from headlines or full articles.  
- Clean and intuitive **Streamlit UI** — just enter news text and click **Predict**.  
- Works with small datasets using **bigram TF-IDF** and class balancing.  
- Lightweight and easy to deploy.

---

## Dataset

- File: `news.csv`  
- Columns:
  - `title` → News headline  
  - `text` → Full news content  
  - `label` → Either `real` or `fake`  

**Example rows:**

| title | text | label |
|-------|------|-------|
| Virat Kohli scores century in World Cup final | Virat Kohli smashed 110 runs against Australia, leading India to victory. | real |
| Government to charge ₹10 per WhatsApp message | A viral message claims users will be charged for every WhatsApp message. | fake |

> Make sure `news.csv` is in the **same folder** as `app.py`.

---

## Installation

1. Install **Python 3.9+**  
2. Install required libraries:

```bash
pip install pandas scikit-learn streamlit
