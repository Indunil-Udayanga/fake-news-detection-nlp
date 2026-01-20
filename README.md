# Fake News Detection using NLP and Machine Learning

This project implements a **Fake News Detection system** using **Natural Language Processing (NLP)** and **Machine Learning** techniques.  
The goal is to classify news articles as **Real** or **Fake** based on their textual content.

---

## 🚀 Features
- Text preprocessing and cleaning
- Feature extraction using **TF-IDF Vectorization**
- Model comparison using multiple ML algorithms:
  - Logistic Regression
  - K-Nearest Neighbors (KNN)
  - Multinomial Naive Bayes
  - Random Forest
  - Linear SVC (**best performing model**)
- Ready for deployment (Flask compatible)
- Evaluation using accuracy, precision, recall, and F1-score

---

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression / KNN / Naive Bayes / Random Forest / Linear SVC
- Jupyter Notebook

## 🔬 Machine Learning Workflow
1. **Data Loading** – Load and inspect the dataset  
2. **Text Preprocessing** – Clean text, remove stopwords, handle punctuation  
3. **Train-Test Split** – Divide data into training and testing sets  
4. **Feature Extraction** – Convert text into numerical features using **TF-IDF**  
5. **Model Training** – Train multiple models:  
   - Logistic Regression  
   - K-Nearest Neighbors (KNN)  
   - Multinomial Naive Bayes  
   - Random Forest  
   - Linear SVC  
6. **Model Evaluation** – Evaluate models using:  
   - Accuracy  
   - Precision  
   - Recall  
   - F1-Score  
7. **Model Selection** – **Linear SVC** found to be the best performing model  
8. **Deployment** – Model can be integrated into a Flask web app for real-time predictions  

---

## 📊 Model Performance
| Model                      | Accuracy | Precision | Recall  | F1-Score |
|----------------------------|---------|-----------|---------|----------|
| Logistic Regression        | 0.9514  | 0.9420    | 0.9604  | 0.9511   |
| Naive Bayes                | 0.8791  | 0.9736    | 0.7757  | 0.8634   |
| K-Nearest Neighbors (KNN)  | 0.5808  | 0.5406    | 0.9932  | 0.7001   |
| Random Forest              | 0.9309  | 0.9485    | 0.9091  | 0.9284   |
| **Linear SVC (Best)**      | **0.9636** | **0.9566** | **0.9702** | **0.9634** |

---

## 📂 Dataset

The dataset used in this project contains labeled news articles classified as **Fake** or **Real**.  

> ⚠️ **Note:** The dataset is **not included** in this repository due to its large size.  

You can download it directly from Kaggle using the Kaggle API
---
## 📝 Important Note
- **No `.pkl` files are included or uploaded** in this repository.  

