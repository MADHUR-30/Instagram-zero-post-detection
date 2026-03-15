# Instagram Zero-Post Detection using Machine Learning

## Project Overview

This project analyzes Instagram user behavior to identify users who are likely to stop posting content (Zero-Post users). The system uses Machine Learning to predict inactivity risk based on engagement metrics and user activity patterns.

The goal of the project is to help social media platforms detect inactive users early and provide recommendations to improve engagement.

---

## Problem Statement

Many Instagram users gradually stop posting content. Detecting such users early can help improve engagement strategies and user retention.

This project predicts whether a user is at risk of becoming a **Zero-Post user** based on their platform activity.

---

## Dataset Description

The dataset contains Instagram user activity information such as:

* Age and gender
* Country and location type
* Income level and education
* Daily Instagram usage
* Sessions per day
* Likes and comments activity
* Direct messages
* Followers and following count
* Time spent on feed and reels
* Notification response rate
* User engagement score

These features help analyze behavioral patterns of users.

---

## Exploratory Data Analysis (EDA)

Several visualizations were created to understand the dataset:

* Age Distribution of Users
* Gender Distribution
* Top 10 Countries by User Count
* Urban vs Rural vs Suburban Distribution
* Income Level Distribution
* Employment Status Distribution
* Education Level Distribution
* Relationship Status Distribution
* User Engagement Patterns
* Clustering Visualization of Users

These visualizations help identify trends in Instagram usage.

---

## Machine Learning Model

The project uses the following machine learning techniques:

* Data Preprocessing
* Feature Selection
* Handling Class Imbalance using SMOTE
* Model Training using XGBoost Classifier
* Model Evaluation using Accuracy, Precision, Recall, and F1-score

The model predicts whether a user is at risk of becoming a Zero-Post user.

---

## Streamlit Dashboard

An interactive dashboard was built using **Streamlit** to visualize data and make predictions.

Features of the dashboard:

* User activity analytics
* Interactive charts and graphs
* Zero-Post prediction system
* Business recommendations based on risk level

Users can enter activity metrics and check if the account is at risk.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* XGBoost
* Streamlit

---

## Project Structure

```
Instagram-zero-post-detection
│
├── app.py
├── model.pkl
├── scaler.pkl
├── instagram_dataset.csv
├── Zero_Post_Analysis.ipynb
├── requirements.txt
└── README.md
```

---

## How to Run the Project

1. Clone the repository

```
git clone https://github.com/yourusername/instagram-zero-post-detection.git
```

2. Install dependencies

```
pip install -r requirements.txt
```

3. Run the Streamlit app

```
streamlit run app.py
```

---

## Business Impact

This project can help social media platforms:

* Detect inactive users early
* Improve user engagement strategies
* Provide personalized recommendations
* Increase platform retention

---

## Author

Madhur Sharma
B.Tech Computer Science Engineering
