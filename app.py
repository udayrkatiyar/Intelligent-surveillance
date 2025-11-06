from ultralytics import YOLO
from flask import Flask, request, jsonify
import cv2, base64, numpy as np

app = Flask(__name__)
model = YOLO("yolov8n.pt")

inside, entered, exited = 0, 0, 0

@app.route("/detect", methods=["POST"])
def detect_people():
    global inside, entered, exited
    data = request.get_json()
    img_data = data['image'].split(",")[1]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(img_data), np.uint8), cv2.IMREAD_COLOR)

    results = model(img, verbose=False)
    people = [b for b in results[0].boxes if int(b.cls[0]) == 0]
    inside = len(people)

    return jsonify({
        "inside": inside,
        "entered": entered,
        "exited": exited
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)