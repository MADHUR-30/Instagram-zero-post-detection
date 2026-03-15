import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# ==================================================
# CONFIG
# ==================================================
st.set_page_config(
    page_title="Instagram Zero-Post Analytics",
    layout="wide",
    page_icon="📊"
)

sns.set_theme(style="whitegrid", palette="Set2")

FEATURE_COLUMNS = [
    "daily_active_minutes_instagram",
    "sessions_per_day",
    "likes_given_per_day",
    "comments_written_per_day",
    "dms_sent_per_week",
    "followers_count",
    "following_count",
    "time_on_feed_per_day",
    "time_on_reels_per_day",
    "notification_response_rate"
]

# ==================================================
# LOAD DATA & MODEL
# ==================================================
@st.cache_data
def load_data():
    df = pd.read_csv("instagram_usage_lifestyle.csv")
    return df[df["app_name"] == "Instagram"].dropna()

@st.cache_resource
def load_model():
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    return model, scaler

df = load_data()
model, scaler = load_model()

# ==================================================
# SIDEBAR
# ==================================================
st.sidebar.title("📌 Navigation")
menu = st.sidebar.radio(
    "Select Section",
    ["Overview", "Zero-Post Prediction", "EDA", "Model Performance"]
)

# ==================================================
# OVERVIEW
# ==================================================
if menu == "Overview":
    st.title("📊 Instagram Zero-Post Analytics Dashboard")
    st.caption("High-level insights into user behavior and inactivity risk")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Users", f"{len(df):,}")
    col2.metric("Avg Engagement Score", round(df["user_engagement_score"].mean(), 2))
    col3.metric("Avg Posts / Week", round(df["posts_created_per_week"].mean(), 2))

    st.markdown("---")

    st.subheader("📈 Daily Active Minutes Distribution")
    st.caption("Shows how much time users spend on Instagram daily")

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(df["daily_active_minutes_instagram"], bins=30, ax=ax)
    ax.set_xlabel("Minutes per Day")
    ax.set_ylabel("User Count")
    st.pyplot(fig)

    st.info(
        "📌 Insight: Majority of users are low to moderate consumers. "
        "Low active minutes often correlate with higher Zero-Post risk."
    )

# ==================================================
# EDA SECTION
# ==================================================
elif menu == "EDA":
    st.title("📈 Exploratory Data Analysis (EDA)")
    st.caption("Understanding user demographics and lifestyle distribution")

    # ---------- ROW 1 ----------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Age Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["age"], bins=30, kde=True, ax=ax)
        ax.set_xlabel("Age")
        ax.set_ylabel("Users")
        st.pyplot(fig)
        st.caption("📌 Most Instagram users fall into young and middle-age groups.")

    with col2:
        st.subheader("Gender Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x="gender", data=df, ax=ax)
        ax.set_xlabel("Gender")
        ax.set_ylabel("Users")
        st.pyplot(fig)
        st.caption("📌 Helps identify engagement differences across gender groups.")

    # ---------- ROW 2 ----------
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Top 10 Countries by User Count")
        fig, ax = plt.subplots(figsize=(6, 4))
        df["country"].value_counts().head(10).plot(kind="bar", ax=ax)
        ax.set_xlabel("Country")
        ax.set_ylabel("Users")
        st.pyplot(fig)
        st.caption("📌 Shows geographic concentration of users.")

    with col4:
        st.subheader("Urban vs Rural vs Suburban")
        fig, ax = plt.subplots(figsize=(6, 4))
        df["urban_rural"].value_counts().plot(
            kind="pie", autopct="%1.1f%%", ax=ax
        )
        ax.set_ylabel("")
        st.pyplot(fig)
        st.caption("📌 Living environment affects digital activity patterns.")

    # ---------- ROW 3 ----------
    col5, col6, col7 = st.columns(3)

    with col5:
        st.subheader("Income Level")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(x="income_level", data=df, ax=ax)
        ax.set_ylabel("Users")
        st.pyplot(fig)

    with col6:
        st.subheader("Employment Status")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(x="employment_status", data=df, ax=ax)
        ax.set_ylabel("Users")
        st.pyplot(fig)

    with col7:
        st.subheader("Education Level")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(x="education_level", data=df, ax=ax)
        ax.set_ylabel("Users")
        st.pyplot(fig)

    st.info(
        "📌 These socioeconomic factors help explain posting consistency "
        "and engagement variability."
    )

# ==================================================
# MODEL PERFORMANCE
# ==================================================
elif menu == "Model Performance":
    st.title("🤖 Model Performance Evaluation")
    st.caption("Binary Zero-Post Detection using XGBoost")

    X = df[FEATURE_COLUMNS]
    y = ((df["posts_created_per_week"] == 0) & (df["user_engagement_score"] < 3)).astype(int)

    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:, 1]

    st.subheader("Classification Report")
    st.text(classification_report(y, y_pred))

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(confusion_matrix(y, y_pred), annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
        st.caption("📌 Shows correct vs incorrect Zero-Post predictions.")

    with col2:
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y, y_prob)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
        ax.plot([0, 1], [0, 1], "--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        st.pyplot(fig)
        st.caption("📌 Evaluates trade-off between sensitivity and specificity.")

# ==================================================
# ZERO-POST PREDICTION + BUSINESS LOGIC
# ==================================================
elif menu == "Zero-Post Prediction":
    st.title("🎯 Zero-Post Risk Prediction")
    st.caption("Predict inactivity risk and get business recommendations")

    col1, col2 = st.columns(2)

    with col1:
        daily_active = st.slider("Daily Active Minutes", 0, 300, 5)
        sessions = st.slider("Sessions per Day", 0, 10, 1)
        likes = st.slider("Likes Given per Day", 0, 100, 1)
        comments = st.slider("Comments per Day", 0, 50, 0)
        dms = st.slider("DMs Sent per Week", 0, 50, 0)

    with col2:
        followers = st.number_input("Followers", 0, 1_000_000, 300)
        following = st.number_input("Following", 0, 1_000_000, 800)
        feed_time = st.slider("Time on Feed (min)", 0, 300, 3)
        reels_time = st.slider("Time on Reels (min)", 0, 300, 2)
        notif_rate = st.slider("Notification Response Rate", 0.0, 1.0, 0.1)

    user_df = pd.DataFrame([[
        daily_active, sessions, likes, comments, dms,
        followers, following, feed_time, reels_time, notif_rate
    ]], columns=FEATURE_COLUMNS)

    user_scaled = scaler.transform(user_df)
    prob = model.predict_proba(user_scaled)[0][1]

    st.subheader(f"📌 Zero-Post Risk Score: {round(prob*100, 2)}%")

    if prob > 0.7:
        st.error("⚠️ HIGH RISK")
        st.markdown("""
        **Recommended Actions**
        - Push posting reminders  
        - Promote Reels & trending content  
        - Offer creator incentives  
        - Re-engagement campaigns  
        """)
    elif prob > 0.4:
        st.warning("⚠️ MODERATE RISK")
        st.markdown("""
        **Recommended Actions**
        - Increase story activity  
        - Encourage comments & DMs  
        - Use trending hashtags  
        """)
    else:
        st.success("✅ LOW RISK")
        st.markdown("""
        **Recommended Actions**
        - Maintain posting schedule  
        - Optimize posting time  
        - Experiment with new formats  
        """)

# ==================================================
# FOOTER
# ==================================================
st.markdown("---")
st.caption("🚀 Instagram Zero-Post Detection | ML + Business Intelligence App")
