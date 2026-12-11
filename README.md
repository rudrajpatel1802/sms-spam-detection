# 📩 SMS Spam Detection Using NLP and Machine Learning

## 📌 Project Overview

This project focuses on detecting spam SMS messages using Natural Language Processing (NLP) and Machine Learning.

The main objective is to classify SMS messages into two categories:

- **Spam (1):** Unwanted, promotional, or potentially fraudulent messages.
- **Ham (0):** Genuine and legitimate messages.

The project involves text preprocessing, feature extraction using TF-IDF, and training multiple Machine Learning classification algorithms to identify spam messages.

A **Support Vector Machine (SVM) with a Linear Kernel** was selected based on its spam detection performance.

The project also includes an interactive **Streamlit web application** that allows users to enter SMS messages and instantly check whether they are spam or legitimate.

## 🎯 Objectives

- Understand and implement Natural Language Processing techniques.
- Analyze and preprocess an SMS text dataset.
- Perform text cleaning and tokenization.
- Remove unnecessary words using stopwords.
- Apply stemming to normalize words.
- Convert text into numerical features using TF-IDF.
- Compare multiple Machine Learning classification algorithms.
- Evaluate model performance using classification metrics.
- Build an interactive Streamlit application for spam detection.

## 📊 Dataset

**Dataset:** SMS Spam Collection Dataset

**Source:** [Kaggle – SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

Dataset information after preprocessing:

- Total Messages: 5,169
- Ham Messages: 4,516
- Spam Messages: 653
- Total Features: 2 (target and text)
- Target Variable: `target`

The dataset contains two columns:

- `target`: Message classification (ham or spam).
- `text`: Original SMS message.

**Note:** The dataset is imbalanced, as the number of legitimate messages is significantly higher than the number of spam messages.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- TF-IDF Vectorizer
- Jupyter Notebook
- Streamlit
- Pickle

## ⚙️ NLP and Machine Learning Workflow

1. Data Collection and Loading
2. Data Exploration and Understanding
3. Exploratory Data Analysis (EDA)
4. Duplicate Removal
5. Target Variable Encoding
6. Text Preprocessing
7. Lowercase Conversion
8. Tokenization using NLTK
9. Special Character Removal
10. Stopword Removal
11. Stemming using Porter Stemmer
12. Feature Extraction using TF-IDF
13. Train-Test Split
14. Model Training and Comparison
15. Model Evaluation
16. Model Selection
17. Model Saving using Pickle
18. Streamlit Web Application Development

## 🤖 Models Compared

The following Machine Learning algorithms were evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Support Vector Machine (SVM)

After comparing their performance, **SVM with a Linear Kernel** was selected as the final model, considering its spam-class recall and F1-score.

## 🏆 Final Model

**Algorithm:** Support Vector Classifier (SVC)  
**Kernel:** Linear  
**Feature Extraction:** TF-IDF Vectorizer  
**Text Preprocessing:** NLTK and Porter Stemmer  
**Train-Test Split:** 80:20  
**Random State:** 42  
**Stratification:** Applied

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | SVC |
| Kernel | Linear |
| TF-IDF max_features | 3000 |
| Test Size | 20% |
| Random State | 42 |

## 📈 Model Performance

The following are the preliminary evaluation results obtained during model comparison:

| Model | Accuracy |
|---|---:|
| Multinomial Naive Bayes | Approximately 98% |
| Logistic Regression | 95.45% |
| Linear SVM | 97.87% |

### Linear SVM Classification Report

| Evaluation Metric | Ham (0) | Spam (1) |
|---|---:|---:|
| Precision | 98% | 97% |
| Recall | 100% | 86% |
| F1-Score | 99% | 91% |

**Overall Accuracy:** 97.87%

**Observations:**

- The model correctly identifies most legitimate messages.
- The spam class achieves approximately 86% recall.
- The spam class F1-score is approximately 91%.
- SVM provides a good balance between precision and recall for spam detection.

**Note:** These are preliminary results from the initial model evaluation. The TF-IDF vectorizer was initially fitted before the train-test split, which can introduce data leakage. A leakage-free evaluation using a Scikit-learn Pipeline is recommended before treating these scores as final benchmark results.

## 🌐 Streamlit Web Application

The project includes an interactive web application developed using Streamlit.

### Application Features

- Enter SMS messages for classification.
- Detect spam and legitimate messages.
- Display instant prediction results.
- Interactive and user-friendly interface.
- Professional dark-themed UI.
- Clear visual distinction between spam and ham results.

The application uses the saved SVM model, TF-IDF vectorizer, and Porter Stemmer to preprocess and classify user-entered messages.

## 📁 Project Structure

```text
SMS_Spam_Classifier/
│
├── app.py
├── requirements.txt
│
├── model/
│   ├── spam_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── porter_stemmer.pkl
│
├── dataset/
│   └── spam.csv
│
└── notebooks/
    └── spam_classifier.ipynb
```

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/sms-spam-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd sms-spam-detection
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📝 Input Format

The application accepts individual SMS messages as text input.

Example:

**Spam Message:**

```text
Congratulations! You have won a free iPhone.
Claim your prize now!
```

**Expected Prediction:** SPAM

**Ham Message:**

```text
Hey, are you coming to college tomorrow?
```

**Expected Prediction:** HAM

## 🔮 Future Improvements

- Improve spam detection performance.
- Apply a leakage-free Machine Learning pipeline.
- Experiment with additional NLP techniques.
- Implement spam probability and confidence indicators.
- Add message prediction history.
- Test the model on more real-world SMS messages.
- Deploy the application using Streamlit Community Cloud.
- Explore advanced NLP and Deep Learning approaches.

## 👨‍💻 Author

**Rudra Patel**

GitHub: [rudrajpatel1802](https://github.com/rudrajpatel1802)

---

⭐ If you find this project useful, consider giving the repository a star!

**Disclaimer:** This project is developed for educational and demonstration purposes. It should not be considered a production-level SMS security or fraud detection system.
