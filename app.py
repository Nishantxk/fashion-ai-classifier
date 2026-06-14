import torch
import gradio as gr
from model import FashionCNN
from pipeline import preprocess_sketch, CLOTHING_LABELS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize and load model
model = FashionCNN().to(device)
try:
    model.load_state_dict(torch.load('model.pth', map_location=device))
    print("🎯 Pre-trained weights loaded successfully!")
except FileNotFoundError:
    print("⚠️ 'model.pth' not found. Please run 'python train.py' first to train the network.")

model.eval()

def predict_clothing(sketch_input):
    tensor_input = preprocess_sketch(sketch_input)
    if tensor_input is None: 
        return "Draw a piece of clothing first!"
    
    tensor_input = tensor_input.to(device)
    
    with torch.no_grad():
        raw_predictions = model(tensor_input)
        probabilities = torch.nn.functional.softmax(raw_predictions[0], dim=0)

    return {CLOTHING_LABELS[i]: float(probabilities[i]) for i in range(10)}

# Gradio Interface Deployment
app_interface = gr.Interface(
    fn=predict_clothing,
    inputs=gr.Sketchpad(label="Draw a clothing shape (ex: a T-shirt, a dress, a bag, a boot)"),
    outputs=gr.Label(num_top_classes=3, label="AI Wardrobe Analysis"),
    title="👗 Self-Trained Fashion AI Wardrobe",
    description="Draw a basic outline of an apparel item, and your custom network will categorize it live."
)

if __name__ == '__main__':
    app_interface.launch(share=True)