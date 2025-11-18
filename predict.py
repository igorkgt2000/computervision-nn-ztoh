#denne fil bruges til at lave predictions på nye billeder efter modellen er trænet

import torch
from torchvision import transforms
from PIL import Image
import os

from model import BigCatStripesCNN
from config import *

#load_model loader den trænede model fra disk så vi kan bruge den til predictions
def load_model(model_path):
    
    #loader checkpoint med alt vores gemte data
    checkpoint = torch.load(model_path, map_location=DEVICE)
    
    #henter klasse navne fra checkpoint
    class_names = checkpoint.get('class_names', ['hest', 'lion', 'tiger', 'zebra'])
    
    #laver model instance med det rigtige antal klasser
    model = BigCatStripesCNN(num_classes=len(class_names))
    
    #loader model vægtene
    model.load_state_dict(checkpoint['model_state_dict'])
    
    #flytter til device og sætter i eval mode
    model = model.to(DEVICE)
    model.eval()
    
    print(f"Model loaded fra {model_path}")
    print(f"Trænet til epoch {checkpoint['epoch']+1}")
    print(f"Validation accuracy: {checkpoint['valid_acc']:.2f}%")
    print(f"Klasser: {class_names}")
    
    return model, class_names

#get_transform returner samme transform vi brugte til validation så billederne bliver preprocessed ens
def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

#predict_image tager et billede path og returner prediction med confidence
def predict_image(model, image_path, class_names, transform):
    
    #loader billedet med PIL
    image = Image.open(image_path).convert('RGB')
    
    #gemmer original så vi kan vise det senere hvis vi vil
    original_image = image.copy()
    
    #transformer billedet og tilføjer batch dimension
    image_tensor = transform(image).unsqueeze(0) #unsqueeze(0) laver shape fra (3,224,224) til (1,3,224,224)
    image_tensor = image_tensor.to(DEVICE)
    
    #prediction uden gradient beregning
    with torch.no_grad():
        outputs = model(image_tensor)
        
        #softmax giver os probabilities der summer til 1
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        #finder klassen med højest probability
        confidence, predicted_class = torch.max(probabilities, 1)
        
        predicted_class = predicted_class.item()
        confidence = confidence.item()
    
    return {
        'class': class_names[predicted_class],
        'class_idx': predicted_class,
        'confidence': confidence,
        'probabilities': probabilities[0].cpu().numpy(),
        'original_image': original_image
    }

#predict bruges når man vil predicte fra terminal
def predict_from_path(image_path):
    
    #checker om modellen findes
    model_path = os.path.join(SAVE_DIR, MODEL_SAVE_NAME)
    if not os.path.exists(model_path):
        print(f"Model ikke fundet på {model_path}")
        print(f"Træn først modellen ved at køre train.py")
        return None
    
    #checker om billedet findes
    if not os.path.exists(image_path):
        print(f"Billede ikke fundet: {image_path}")
        return None
    
    #loader model og laver prediction
    model, class_names = load_model(model_path)
    transform = get_transform()
    
    result = predict_image(model, image_path, class_names, transform)
    
    #printer resultat pænt
    print(f"\nBillede: {image_path}")
    print(f"Prediction: {result['class']}")
    print(f"Confidence: {result['confidence']*100:.2f}%")
    print(f"\nAlle probabilities:")
    for i, (class_name, prob) in enumerate(zip(class_names, result['probabilities'])):
        print(f"   {class_name}: {prob*100:.2f}%")
    
    return result

#main til at teste prediction scriptet
if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <billede_sti>")
        print("\nEksempel:")
        print("  python predict.py datasets/validering/tiger/billede.jpg")
    else:
        image_path = sys.argv[1]
        predict_from_path(image_path)
