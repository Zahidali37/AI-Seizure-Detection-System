import os
import numpy as np
import pandas as pd
import requests

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# -----------------------------
# 🔔 TELEGRAM ALERT FUNCTION
# -----------------------------
def send_telegram_alert():
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not bot_token or not chat_id:
        return

    message = "⚠️ Seizure Risk Detected! Please check immediately!"

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

    data = {
        "chat_id": chat_id,
        "text": message
    }

    try:
        response = requests.post(url, data=data)
        print("📡 Telegram Response:", response.text)  # 🔥 DEBUG LINE
    except Exception as e:
        print("❌ Telegram Error:", e)


# -----------------------------
# 1. CREATE FAKE DATASET
# -----------------------------
np.random.seed(42)

normal_heart = np.random.normal(70, 10, 200)
normal_movement = np.random.normal(1, 0.5, 200)
normal_label = np.zeros(200)

seizure_heart = np.random.normal(120, 15, 200)
seizure_movement = np.random.normal(5, 1.5, 200)
seizure_label = np.ones(200)

heart = np.concatenate([normal_heart, seizure_heart])
movement = np.concatenate([normal_movement, seizure_movement])
labels = np.concatenate([normal_label, seizure_label])

data = pd.DataFrame({
    "heart_rate": heart,
    "movement": movement,
    "label": labels
})


# -----------------------------
# 2. SPLIT DATA
# -----------------------------
X = data[["heart_rate", "movement"]]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -----------------------------
# 3. TRAIN MODEL
# -----------------------------
model = RandomForestClassifier()
model.fit(X_train, y_train)


# -----------------------------
# 4. ACCURACY
# -----------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)


# -----------------------------
# 5. TEST INPUT
# -----------------------------
test_input = pd.DataFrame(
    [[130, 6]],
    columns=["heart_rate", "movement"]
)

prediction = model.predict(test_input)


# -----------------------------
# 6. ALERT SYSTEM
# -----------------------------
if prediction[0] == 1:
    print("⚠️ ALERT: Seizure Risk Detected!")
    send_telegram_alert()
else:
    print("✅ Normal Condition")