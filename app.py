# Web UI for drag-and-drop image classification - uses Gradio for the interface

import gradio as gr
import torch
from PIL import Image
import os

from model import BigCatStripesCNN
from predict import load_model, get_transform, predict_image
from config import *

# Global variables for the model so we don't have to load it every time
model = None
class_names = None
transform = None

# initialize_model loads the model at startup
def initialize_model():
    global model, class_names, transform
    
    model_path = os.path.join(SAVE_DIR, MODEL_SAVE_NAME)
    
    if not os.path.exists(model_path):
        print("Model not found!")
        print(f"Please train the model first by running: python train.py")
        return False
    
    print("Loading model...")
    model, class_names = load_model(model_path)
    transform = get_transform()
    print("Model loaded successfully!")
    
    return True

# predict_from_image is the function Gradio calls when an image is uploaded
def predict_from_image(image):
    
    if model is None:
        return "Model not loaded. Please train the model first!"
    
    if image is None:
        return "Please upload an image!"
    
    # Make prediction
    try:
        # Save temporarily so predict_image can load it
        temp_path = "temp_prediction.jpg"
        Image.fromarray(image).save(temp_path)
        
        result = predict_image(model, temp_path, class_names, transform)
        
        # Delete temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        # Format output text
        output_text = f"""
**Prediction:** {result['class']}

**Confidence:** {result['confidence']*100:.2f}%

**All Class Probabilities:**
"""
        
        # Add probabilities for all classes
        for i, class_name in enumerate(class_names):
            prob = result['probabilities'][i] * 100
            output_text += f"\n- {class_name}: {prob:.2f}%"
        
        return output_text
        
    except Exception as e:
        return f"Prediction error: {str(e)}"

# main starts the entire app
def main():
    
    print("=" * 70)
    print("COMPUTER VISION NEURAL NETWORK ZTOH CLASSIFIER - WEB UI")
    print("=" * 70)
    
    # Load model first
    success = initialize_model()
    
    if not success:
        print("\nCannot start UI without trained model.")
        print("Please run: python train.py")
        return
    
    # Create a simple Gradio interface
    print("\nStarting web server...")
    
    interface = gr.Interface(
        fn=predict_from_image,
        inputs=gr.Image(label="Upload an image of a lion, tiger, horse, or zebra"),
        outputs=gr.Markdown(label="Prediction Results"),
        title="Computer Vision Neural Network ZtoH Classifier",
        description="Upload an image to classify it as a lion, tiger, horse, or zebra. Model trained from scratch with ResNet18.",
        examples=None,
        theme="default"
    )
    
    #launcher interfacet
    print("Opening in your browser...")
    interface.launch(
        server_name="127.0.0.1",
        server_port=7862,
        share=False,
        inbrowser=True
    )

if __name__ == '__main__':
    main()
