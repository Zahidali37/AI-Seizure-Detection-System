import requests

url = "http://127.0.0.1:5000/alert"

data = {
    "message": "Seizure Risk Detected!",
    "level": "HIGH"
}

requests.post(url, json=data)

print("Alert sent!")