"""
Prediction code shared by both web apps (app.py = Gradio, streamlit_app.py = Streamlit).

How a prediction works:
  1. Find faces in the photo with OpenCV's Haar-cascade face detector.
  2. Crop each face -> grayscale -> resize to 48x48 -> scale to [-1, 1]   (same as training)
  3. Run the CNN -> softmax -> probability of each of the 7 emotions.
  4. Draw a box + the predicted emotion on the photo.
"""
from pathlib import Path

import cv2
import torch

from model import EMOTIONS, IMG_SIZE, EmotionCNN

MODEL_PATH = Path(__file__).parent / "outputs" / "best_model.pth"
EMOJI = {"angry": "😠", "disgust": "🤢", "fear": "😨", "happy": "😄",
         "neutral": "😐", "sad": "😢", "surprise": "😲"}
COLORS = {"angry": (230, 57, 70), "disgust": (106, 153, 78), "fear": (131, 56, 236), "happy": (255, 190, 11),
          "neutral": (140, 140, 140), "sad": (58, 134, 255), "surprise": (251, 86, 7)}

model = EmotionCNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


@torch.no_grad()
def classify_face(gray_face):
    """gray_face: 2-D uint8 array (any size) -> dict {emotion: probability}"""
    face = cv2.resize(gray_face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(face).float().div(255).sub(0.5).div(0.5)[None, None]   # (1,1,48,48)
    # average the face and its mirror image (same test-time trick as in evaluate.py)
    probs = (model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)) / 2
    return {e: float(p) for e, p in zip(EMOTIONS, probs[0])}


def analyse(image):
    """image: RGB numpy array -> (annotated image, probabilities of the main face, text)"""
    if image is None:
        return None, None, "Upload a photo or use the webcam."
    img = image.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    if len(faces) == 0:
        # No face found: assume the whole picture is a face (e.g. an already-cropped face like FER2013)
        probs = classify_face(gray)
        top = max(probs, key=probs.get)
        return img, probs, f"No face detected - classified the whole image: {EMOJI[top]} **{top}**"

    results = []
    thickness = max(2, img.shape[1] // 300)
    for (x, y, w, h) in faces:
        probs = classify_face(gray[y:y + h, x:x + w])
        top = max(probs, key=probs.get)
        results.append((w * h, probs, top))
        color = COLORS[top]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        label = f"{top} {probs[top] * 100:.0f}%"
        scale = max(0.6, w / 200)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(img, (x, y - th - 12), (x + tw + 8, y), color, -1)
        cv2.putText(img, label, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)

    results.sort(key=lambda r: -r[0])                  # biggest face first
    summary = ", ".join(f"{EMOJI[t]} {t}" for _, _, t in results)
    return img, results[0][1], f"**{len(faces)} face(s) found:** {summary}"
