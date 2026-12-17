"""
Web app (deployment) for Facial Emotion Recognition, built with Gradio.

The prediction itself (face detection + CNN) is in predictor.py.

Run locally:  python app.py     then open http://127.0.0.1:7860
"""
from pathlib import Path

import gradio as gr

from model import EMOTIONS
from predictor import EMOJI, analyse     # face detection + CNN prediction (shared with streamlit_app.py)


def analyse_stream(frame):
    out, probs, _ = analyse(frame)
    return out, probs


examples_dir = Path(__file__).parent / "examples"
examples = sorted(str(p) for p in examples_dir.glob("*")) if examples_dir.exists() else []

with gr.Blocks(title="Facial Emotion Recognition") as demo:
    gr.Markdown(
        "# 😄 Facial Emotion Recognition\n"
        "A **CNN trained from scratch on FER2013** (35,887 faces, 7 emotions). "
        "Upload a photo or use your webcam - every detected face gets an emotion.\n\n"
        "Emotions: " + "  ".join(f"{EMOJI[e]} {e}" for e in EMOTIONS))

    with gr.Tab("📷 Photo"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", sources=["upload", "webcam", "clipboard"], label="Input photo")
                btn = gr.Button("Detect emotion", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Result")
                out_txt = gr.Markdown()
                out_lbl = gr.Label(num_top_classes=7, label="Probabilities (largest face)")
        if examples:
            gr.Examples(examples, inputs=inp, outputs=[out_img, out_lbl, out_txt],
                        fn=analyse, run_on_click=True, cache_examples=False)
        btn.click(analyse, inp, [out_img, out_lbl, out_txt])
        inp.upload(analyse, inp, [out_img, out_lbl, out_txt])

    with gr.Tab("🎥 Live webcam"):
        with gr.Row():
            cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
            with gr.Column():
                live_img = gr.Image(label="Live result")
                live_lbl = gr.Label(num_top_classes=7, label="Probabilities")
        cam.stream(analyse_stream, cam, [live_img, live_lbl], stream_every=0.2)

    gr.Markdown("Model: 4-block VGG-style CNN (Conv-BN-ReLU x2 + MaxPool + Dropout) -> GAP -> FC. "
                "Face detection: OpenCV Haar cascade.")

if __name__ == "__main__":
    demo.launch()
