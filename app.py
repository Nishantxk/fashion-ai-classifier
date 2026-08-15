from pathlib import Path
import os

import gradio as gr
import torch

from model import FashionCNN
from pipeline import CLOTHING_LABELS, preprocess_sketch

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = FashionCNN().to(DEVICE)
model_ready = False
model_error = ""

try:
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model_ready = True
except FileNotFoundError:
    model_error = "Model weights are missing. Run `python train.py` to create model.pth."
except (RuntimeError, KeyError, TypeError) as error:
    model_error = f"Model weights could not be loaded: {error}"

model.eval()


def prediction_message():
    if model_ready:
        return "Model ready · Running on " + ("GPU" if DEVICE.type == "cuda" else "CPU")
    return model_error


def predict_clothing(sketch_input):
    if not model_ready:
        return {}, model_error

    tensor_input = preprocess_sketch(sketch_input)
    if tensor_input is None:
        return {}, "Draw a clothing item on the canvas first."

    tensor_input = tensor_input.to(DEVICE)
    with torch.inference_mode():
        logits = model(tensor_input)
        probabilities = torch.softmax(logits[0], dim=0)

    ranked = torch.argsort(probabilities, descending=True)[:3]
    predictions = {
        CLOTHING_LABELS[index.item()]: float(probabilities[index].item())
        for index in ranked
    }
    top_label = CLOTHING_LABELS[ranked[0].item()]
    confidence = probabilities[ranked[0]].item() * 100
    return predictions, f"Best match: {top_label} · {confidence:.1f}% confidence"


def clear_results():
    return None, {}, "Canvas cleared. Draw an item to begin."


custom_css = """
:root { --radius: 18px; }
.gradio-container { max-width: 1180px !important; margin: 0 auto; }
.hero { padding: 28px 0 14px; }
.hero h1 { margin-bottom: 8px; letter-spacing: -0.04em; }
.hero p { max-width: 680px; font-size: 1.08rem; line-height: 1.6; }
.workspace { border: 1px solid var(--border-color-primary); border-radius: 20px; padding: 18px; }
.step-card { min-height: 126px; }
.step-number { font-size: 1.5rem; font-weight: 700; color: var(--color-accent); }
.status { border-radius: 12px; }
footer { display: none !important; }
"""

with gr.Blocks(title="Fashion AI Classifier") as app_interface:
    with gr.Column(elem_classes="hero"):
        gr.Markdown("# Fashion AI Classifier")
        gr.Markdown(
            "Sketch a clothing item and let the trained Fashion-MNIST model identify it. "
            "Keep the drawing bold, centered, and simple for the best result."
        )

    with gr.Row(elem_classes="workspace"):
        with gr.Column(scale=6):
            sketch = gr.Sketchpad(
                label="Your sketch",
                type="numpy",
                height=420,
                show_label=True,
            )
            with gr.Row():
                analyze = gr.Button("Analyze sketch", variant="primary", scale=2)
                clear = gr.Button("Clear", scale=1)
            gr.Markdown("**Tip:** draw one item using a thick white line on the dark canvas.")

        with gr.Column(scale=5):
            gr.Markdown("## AI result")
            predictions = gr.Label(num_top_classes=3, label="Top matches")
            status = gr.Markdown(prediction_message(), elem_classes="status")

    with gr.Accordion("How it works", open=True):
        with gr.Row():
            with gr.Column(elem_classes="step-card"):
                gr.Markdown("### **1 · Draw**")
                gr.Markdown("Use the canvas to sketch one clothing item, such as a shirt, bag, or shoe.")
            with gr.Column(elem_classes="step-card"):
                gr.Markdown("### **2 · Prepare**")
                gr.Markdown("Your sketch is flattened, converted to grayscale, resized to 28 × 28, and normalized.")
            with gr.Column(elem_classes="step-card"):
                gr.Markdown("### **3 · Classify**")
                gr.Markdown("The CNN compares the shape with patterns learned from the Fashion-MNIST dataset.")
            with gr.Column(elem_classes="step-card"):
                gr.Markdown("### **4 · Read**")
                gr.Markdown("The result shows the three most likely categories and the model confidence.")

    analyze.click(predict_clothing, inputs=sketch, outputs=[predictions, status])
    clear.click(clear_results, outputs=[sketch, predictions, status])


if __name__ == "__main__":
    app_interface.launch(
        theme=gr.themes.Soft(),
        css=custom_css,
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False,
    )
