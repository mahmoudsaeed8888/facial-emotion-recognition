# Facial Emotion Recognition — CNN on FER2013
**AIM401 Deep Learning — Project idea #1: CNN-Based Image Classification + Web-app deployment**

The system takes a photo (or a live webcam stream), finds every face, and classifies the face into one of
**7 emotions**: angry, disgust, fear, happy, neutral, sad, surprise.

| | |
|---|---|
| Dataset | FER2013 (Kaggle `msambare/fer2013`) — 28,709 train + 7,178 test grayscale faces, 48×48 |
| Model | CNN built **from scratch** (no pre-trained model), 4.8 M parameters |
| Test accuracy | **71.0%** (human accuracy on FER2013 is ≈ 65%) |
| Macro F1 | **0.688** |
| Deployment | **Streamlit** web app online on Streamlit Community Cloud (free) + **Gradio** app for local use with live webcam |
| Live demo | 🔗 _(link added after the first deploy)_ |

📄 **Full explanation (Arabic) + expected exam questions:** [Project_Explanation.pdf](Project_Explanation.pdf)

---

## 1. Project files

```
model.py        the CNN architecture
train.py        loads data, trains the model, saves the best weights
evaluate.py     tests the model on the test set, makes plots + report
predictor.py    face detection + CNN prediction (shared by both apps)
streamlit_app.py  online web app (deployed on Streamlit Community Cloud)
app.py          Gradio web app for running locally (has a live-webcam tab)
outputs/        best_model.pth + training_curves.png, confusion_matrix.png, sample_predictions.png, ...
examples/       example faces for the demo (correctly-classified test faces + a 2-face image)
data/           FER2013 (train/ and test/, one folder per emotion)
```

## 2. The pipeline (شرح الخطوات)

### Step 1 — Data
- كل صورة وش رمادي (grayscale) مقاسها 48×48، ومتقسمة في فولدرات باسم الـ emotion.
- قسمنا الـ train لـ **90% train و10% validation** (stratified = كل emotion موجود بنفس النسبة في الاتنين).
  الـ validation بنختار بيها أحسن epoch، والـ test **مبيتشافش خالص** غير في الآخر.
- **Normalization**: البكسلز من [0,255] لـ [-1,1].
- الداتا **imbalanced**: happy فيها 7,215 صورة و disgust فيها 436 بس — عشان كده بنقيس **Macro F1** كمان مش accuracy بس.

### Step 2 — Data augmentation (تقليل الـ overfitting)
كل epoch الموديل بيشوف نسخة "متغيرة شوية" من كل صورة:
horizontal flip، rotation ±10°، shift/zoom 10%، تغيير الإضاءة والـ contrast، و random erasing (بنخبي حتة صغيرة من الوش).

### Step 3 — The CNN (`model.py`)
```
Input 1×48×48
 → Block 1: [Conv3×3 → BatchNorm → ReLU] ×2 → MaxPool → Dropout 0.1   →  64 × 24×24
 → Block 2: same                                     → Dropout 0.2   → 128 × 12×12
 → Block 3: same                                     → Dropout 0.3   → 256 × 6×6
 → Block 4: same                                     → Dropout 0.4   → 512 × 3×3
 → Global Average Pooling → 512
 → Fully Connected 256 → BatchNorm → ReLU → Dropout 0.5
 → Fully Connected 7  → Softmax → probabilities
```
- **Conv layers**: بتتعلم features — الأول edges، بعدين أشكال، بعدين أجزاء الوش (عين، بق، حواجب).
- **MaxPool**: بيصغر الصورة للنص → الموديل يركز على الأهم وأسرع.
- **BatchNorm**: بيخلي التدريب أسرع وأكثر استقرار.
- **Dropout**: بيقفل neurons عشوائي أثناء التدريب → يمنع الـ overfitting.
- **Global Average Pooling**: بدل Flatten كبير → parameters أقل.

### Step 4 — Training (`train.py`)
| Setting | Value | ليه |
|---|---|---|
| Loss | Cross-Entropy + label smoothing 0.1 | الـ labels في FER2013 فيها noise، الـ smoothing بيمنع الموديل يبقى over-confident |
| Optimizer | AdamW, weight decay 0.05 | Adam + L2 regularization |
| LR schedule | OneCycle (max 0.002) | الـ LR يطلع تدريجي وبعدين ينزل → تدريب أسرع ونتيجة أحسن |
| Epochs / batch | 60 / 128 | |
| Model selection | أحسن validation accuracy | بنحفظ `outputs/best_model.pth` |

### Step 5 — Evaluation (`evaluate.py`)
على الـ test set (7,178 صورة مشافهاش قبل كده). بنستخدم **test-time augmentation**: بنتوقع على الصورة
وعلى نسختها المعكوسة (mirror) ونجيب المتوسط.

**Results**

Test accuracy **71.0%**, Macro F1 **0.688** (best validation accuracy 71.7%)

```
              precision    recall  f1-score   support

       angry      0.625     0.672     0.648       958
     disgust      0.785     0.559     0.653       111
        fear      0.601     0.511     0.552      1024
       happy      0.877     0.900     0.888      1774
     neutral      0.638     0.722     0.677      1233
         sad      0.612     0.553     0.581      1247
    surprise      0.805     0.832     0.818       831

    accuracy                          0.710      7178
   macro avg      0.706     0.678     0.688      7178
weighted avg      0.707     0.710     0.707      7178
```

- `outputs/training_curves.png` — loss/accuracy للـ train والـ validation (قريبين من بعض لحد epoch ~38، بعدها الـ train يكمل يتحسن والـ validation يثبت عند ~71.7% = overfitting بسيط، وده سبب إننا بنحفظ أحسن epoch بس).
- `outputs/confusion_matrix.png` — أكتر لخبطة: **disgust → angry** (28%)، **sad → neutral** (19%)، **fear → sad** (17%) — لأنهم شبه بعض فعلًا في الوش.
  أسهل emotions: **happy** (90% recall) و **surprise** (83%) لأن ملامحهم واضحة (ابتسامة / بق وعين مفتوحين).
- `outputs/sample_predictions.png` — أمثلة (أخضر = صح، أحمر = غلط).

### Step 6 — Deployment (`predictor.py` + `streamlit_app.py` / `app.py`)
1. **OpenCV Haar cascade** بيلاقي الوشوش في الصورة.
2. كل وش: crop → grayscale → resize 48×48 → normalize (**نفس preprocessing بتاع التدريب بالظبط**).
3. الـ CNN يطلع احتمالات الـ 7 emotions.
4. بنرسم box ملون + اسم الـ emotion على الصورة، ونعرض الـ probabilities.

فيه tab للصور (upload / webcam snapshot) و tab للـ **live webcam**.

---

## 3. How to run (locally)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU version of PyTorch
pip install -r requirements-train.txt

python train.py                    # ~16 min on a GTX 1660 SUPER (60 epochs × 16 s)
python evaluate.py                 # re-run the test-set evaluation only
streamlit run streamlit_app.py     # the online app, locally:  http://localhost:8501
python app.py                      # Gradio app with live webcam: http://127.0.0.1:7860
```

- `requirements.txt` = only what the online app needs (CPU PyTorch, OpenCV, Streamlit).
- `requirements-train.txt` = that + torchvision, scikit-learn, matplotlib, gradio.

## 4. Online deployment — Streamlit Community Cloud (free)
1. Sign in at **share.streamlit.io** with the GitHub account that owns this repo.
2. **Create app** → *Deploy a public app from GitHub* → repository `mahmoudsaeed8888/facial-emotion-recognition`,
   branch `main`, main file `streamlit_app.py`.
3. **Advanced settings** → Python **3.12** → **Deploy**. The first build takes a few minutes.
4. Every `git push` to `main` redeploys the app automatically.
5. A free app sleeps after a few days without visitors; opening the link wakes it up (≈1 minute).

## 5. Notes / limitations
- FER2013 is a hard dataset: low resolution, noisy labels; ~65–73% is the usual range for CNNs.
- **disgust** has very few images, so it is the weakest class.
- The Haar face detector works best on frontal faces with good light.
- NOTE (hardware): GTX 16xx GPUs give NaN with fp16 mixed precision, so training uses fp32.
