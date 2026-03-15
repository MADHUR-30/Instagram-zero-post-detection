import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# ----------------------------------
# 1. Load Dataset
# ----------------------------------
df = pd.read_csv("instagram_usage_lifestyle.csv")
df = df[df["app_name"] == "Instagram"]
df.dropna(inplace=True)

print("Dataset Loaded")

# ----------------------------------
# 2. Create Binary Zero-Post Label
# ----------------------------------
def label_binary(row):
    if row["posts_created_per_week"] == 0 and row["user_engagement_score"] < 3:
        return 1  # Zero-Post
    return 0      # Non-Zero-Post

df["zero_post"] = df.apply(label_binary, axis=1)

# ----------------------------------
# 3. Feature Selection (Leak-Free)
# ----------------------------------
features = [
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

X = df[features]
y = df["zero_post"]

# ----------------------------------
# 4. Train/Test Split
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# ----------------------------------
# 5. Scaling
# ----------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

# ----------------------------------
# 6. Apply SMOTE
# ----------------------------------
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print("After SMOTE class balance:", np.bincount(y_train_sm))

# ----------------------------------
# 7. Train XGBoost Model
# ----------------------------------
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train_sm, y_train_sm)
print("Model Trained Successfully")

# ----------------------------------
# 8. Save Model & Scaler
# ----------------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("model.pkl and scaler.pkl saved successfully")
