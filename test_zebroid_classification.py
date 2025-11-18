"""
TEST ZEBROID CLASSIFICATION
============================

Dette script tester den reweighted model på zebroids og viser detaljerede predictions.

Du kan bruge dette til at:
1. Se hvad original model forudsiger for zebroids
2. Se hvad reweighted model forudsiger
3. Sammenligne before/after
4. Beslutte om vi skal justere parameters

USAGE:
  python test_zebroid_classification.py
"""

import torch
from pathlib import Path
from PIL import Image

from model import BigCatStripesCNN
from predict import load_model, get_transform
from config import *


def test_model_on_zebroids(model_path: str, model_name: str):
    """
    Tester en model på alle zebroid billeder og viser predictions.
    
    Args:
        model_path: Sti til model fil
        model_name: Beskrivende navn (e.g., "Original" eller "Reweighted")
    """
    print(f"\n{'='*80}")
    print(f"Testing {model_name} Model")
    print(f"{'='*80}\n")
    
    # Load model
    model, class_names = load_model(model_path)
    transform = get_transform()
    
    # Find zebroids
    zebroid_dir = Path('zebroids')
    zebroid_images = list(zebroid_dir.glob('*'))
    
    print(f"Fundet {len(zebroid_images)} zebroid billeder\n")
    
    # Test hver zebroid
    for i, img_path in enumerate(zebroid_images, 1):
        print(f"Zebroid {i}: {img_path.name}")
        print("-" * 80)
        
        # Load og preprocess
        image = Image.open(img_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        # Predict
        model.eval()
        with torch.no_grad():
            output = model(image_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)
            
            # Get top prediction
            top_prob, top_class = torch.max(probs, dim=1)
            predicted_class = class_names[top_class.item()]
            confidence = top_prob.item() * 100
            
            # Print results
            print(f"  Predicted: {predicted_class} ({confidence:.2f}% confidence)")
            print(f"  All probabilities:")
            for j, class_name in enumerate(class_names):
                prob = probs[0, j].item() * 100
                bar = "#" * int(prob / 2)  # Scale to fit terminal
                print(f"    {class_name:8s}: {prob:5.2f}% {bar}")
            print()
    
    print(f"{'='*80}\n")


def main():
    """
    Tester både original og reweighted model (hvis den findes).
    """
    print("="*80)
    print("ZEBROID CLASSIFICATION TEST")
    print("="*80)
    
    # Test original model
    original_path = str(Path(SAVE_DIR) / MODEL_SAVE_NAME)
    test_model_on_zebroids(original_path, "ORIGINAL")
    
    # Test reweighted model hvis den findes
    reweighted_path = 'feature_reweighting_results/reweighted_model.pth'
    if Path(reweighted_path).exists():
        test_model_on_zebroids(reweighted_path, "REWEIGHTED")
        
        print("\n" + "="*80)
        print("SAMMENLIGNING")
        print("="*80)
        print("Sammenlign predictions ovenfor for at se om reweighting hjalp.")
        print("GOAL: Zebroids skal klassificeres som 'hest' i reweighted model.")
    else:
        print("\nReweighted model ikke fundet.")
        print("Kør først: python feature_reweighting_system.py")
    
    print()


if __name__ == '__main__':
    main()

