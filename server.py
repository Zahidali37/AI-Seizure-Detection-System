from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# -----------------------------
# MODEL
# -----------------------------
np.random.seed(42)

X = pd.DataFrame({
    "heart_rate": np.concatenate([
        np.random.normal(70, 10, 200),
        np.random.normal(120, 15, 200)
    ]),
    "movement": np.concatenate([
        np.random.normal(1, 0.5, 200),
        np.random.normal(5, 1.5, 200)
    ])
})

y = np.concatenate([np.zeros(200), np.ones(200)])

model = RandomForestClassifier()
model.fit(X, y)

print("🚀 Server Running Safely")

# -----------------------------
# ALERT API (CRASH PROOF)
# -----------------------------
@app.route('/alert', methods=['POST'])
def alert():
    try:
        data = request.get_json(force=True, silent=True)

        print("📥 RAW DATA:", data)

        if not data:
            return jsonify({"status": "no data"}), 400

        # SAFE HEART RATE PARSING
        raw_hr = str(data.get("heart_rate", "0"))
        match = re.search(r'\d+', raw_hr)
        heart = float(match.group()) if match else 0

        # SAFE MOVEMENT
        try:
            movement = float(data.get("movement", 0))
        except:
            movement = 0

        # MODEL INPUT
        input_df = pd.DataFrame([[heart, movement]],
                                columns=["heart_rate", "movement"])

        prediction = model.predict(input_df)

        print(f"📡 Heart={heart}, Movement={movement}")

        if prediction[0] == 1:
            print("🚨 SEIZURE ALERT 🚨")
            return jsonify({"status": "seizure"}), 200

        return jsonify({"status": "normal"}), 200

    except Exception as e:
        print("❌ ERROR:", str(e))
        return jsonify({"status": "error", "msg": str(e)}), 500


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)