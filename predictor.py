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
EMOJI = {"angry": "😠", "disgust": "🤢", "fear": "😨", "happy": "😄",  # إيموجي يتعرض جنب التوقع
         "neutral": "😐", "sad": "😢", "surprise": "😲"}
COLORS = {"angry": (230, 57, 70), "disgust": (106, 153, 78), "fear": (131, 56, 236), "happy": (255, 190, 11),
          "neutral": (140, 140, 140), "sad": (58, 134, 255), "surprise": (251, 86, 7)} # لكل إحساس لون 

model = EmotionCNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")  # كلاس في OpenCV  , كاشف وشوش


@torch.no_grad()  # هنا إحنا بنتوقع بس (مفيش تدريب)
def classify_face(gray_face):
    face = cv2.resize(gray_face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)  # interpolation بتحسب قيم البيكسل الجديده لما نغير حجم الصوره 
    x = torch.from_numpy(face).float().div(255).sub(0.5).div(0.5)[None, None]   # (1,1,48,48)
    # average the face and its mirror image (same test-time trick as in evaluate.py)
    probs = (model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)) / 2   #بيحسب احتمال كل إحساس باستخدام الصورة الأصلية ومرايتها عشان النتيجه تبقا احسن 
    return {e: float(p) for e, p in zip(EMOTIONS, probs[0])}


def analyse(image):
    if image is None:
        return None, None, "Upload a photo or use the webcam."
    img = image.copy()  # بناخد كوبي عشان منبوظش الصور الاصليه
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) #نحولهه ل جراي 
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))  # اكتشاف الوشوش 
    
    # minNeighbors = 5 => الكاشف بيطلّع عادةً كذا مربع متقارب حوالين نفس الوش. الرقم ده بيقول: "المكان ميتقبلش كوش إلا لو اتكتشف بـ 5 مربعات متقاربة على الأقل
    # minsize => يتجاهل أي وش أصغر من 40×40 بيكسل. بيقلل الإنذارات الكاذبة
    
    if len(faces) == 0:
        # No face found: assume the whole picture is a face (e.g. an already-cropped face like FER2013)
        probs = classify_face(gray)  # بدل ما يرجّع "مفيش وش" ويقف، بيفترض إن الصورة كلها هي الوش ويصنّفها.
        top = max(probs, key=probs.get)  # اسم الإحساس صاحب أعلى احتمال 
        return img, probs, f"No face detected - classified the whole image: {EMOJI[top]} **{top}**"

    results = []
    thickness = max(2, img.shape[1] // 300)   # يحسب سمك خط المربع اللي بيترسم حوالين الوش
    for (x, y, w, h) in faces:
        probs = classify_face(gray[y:y + h, x:x + w])  # نقص الوش من الصورة الرمادي ونصنّفه.
        top = max(probs, key=probs.get)  # # اسم الإحساس صاحب أعلى احتمال 
        results.append((w * h, probs, top))  # نخزّن (مساحة الوش، احتمالاته، إحساسه)

        color = COLORS[top]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)   # مربع حوالين الوش بلون الإحساس.
        
        label = f"{top} {probs[top] * 100:.0f}%" # الكلام اللي هيتكتب"happy 82%". 
        scale = max(0.6, w / 200)   # حجم الخط بيكبر مع عرض الوش
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(img, (x, y - th - 12), (x + tw + 8, y), color, -1)    # مستطيل مليان (-1) بلون الإحساس
        cv2.putText(img, label, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2) # الكلام اللي فوق الوش

    results.sort(key=lambda r: -r[0])                  # biggest face first
    summary = ", ".join(f"{EMOJI[t]} {t}" for _, _, t in results)
    return img, results[0][1], f"**{len(faces)} face(s) found:** {summary}"
