# Fashion AI Classifier

A simple interactive app that classifies hand-drawn clothing sketches with a PyTorch CNN trained on Fashion-MNIST. The Gradio interface includes a drawing canvas, top predictions, confidence scores, and a plain-language **How it works** guide.

## Run locally

```bash
git clone https://github.com/Nishantxk/fashion-ai-classifier.git
cd fashion-ai-classifier
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

The app expects trained weights at `model.pth`. If the file is not already in the repository, create it with:

```bash
python train.py
```

Then start the interface:

```bash
python app.py
```

Open `http://localhost:7860` in your browser. The app automatically uses a GPU when one is available and otherwise runs on CPU.

## How to use it

1. Draw one clothing item in the dark canvas.
2. Use a bold, centered outline and avoid multiple objects.
3. Click **Analyze sketch**.
4. Read the three most likely categories and their confidence scores.
5. Click **Clear** to try another sketch.

## Deploy to Hugging Face Spaces

Hugging Face Spaces is a straightforward host for this Gradio app:

1. Create a new Space and choose **Gradio** as the SDK.
2. Upload `app.py`, `model.py`, `pipeline.py`, `requirements.txt`, `train.py`, and `model.pth`.
3. Wait for the Space to build; the public URL appears on the Space page.

`model.pth` is required for predictions. If it is too large for a normal Git push, use Git LFS or upload it directly in the Space files. The app will still start without it, but it will show a clear setup message instead of failing silently.

## Project structure

- `app.py` — Gradio interface and inference logic
- `model.py` — FashionCNN architecture
- `pipeline.py` — sketch preprocessing and labels
- `train.py` — Fashion-MNIST download and model training
- `model.pth` — generated model weights
