#dette script bruger din trænede model til at predicte labels på downloaded billeder og sorterer dem efter confidence

import torch
import os
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import shutil
from collections import defaultdict

from model import BigCatStripesCNN
from config import *

#auto-labeling settings
SOURCE_DIR = 'datasets/experimental_dataset/downloaded_raw'  #hvor raw downloaded billeder er
OUTPUT_DIR = 'datasets/experimental_dataset/auto_labeled'  #hvor auto-labeled billeder gemmes
MIN_CONFIDENCE = 0.95  #kun gem billeder hvor model er 95%+ sikker
MODEL_PATH = os.path.join(SAVE_DIR, MODEL_SAVE_NAME)

#load_model loader den trænede model
def load_model(model_path):
    
    if not os.path.exists(model_path):
        print(f"FEJL: Model ikke fundet på {model_path}")
        print("Træn først en model med: python train.py")
        return None, None
    
    #load checkpoint
    checkpoint = torch.load(model_path, map_location=DEVICE)
    class_names = checkpoint.get('class_names', ['hest', 'lion', 'tiger', 'zebra'])
    
    #byg model
    model = BigCatStripesCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()
    
    print(f"Model loaded (accuracy: {checkpoint['valid_acc']:.2f}%)")
    
    return model, class_names

#predict_image predicter klasse for et enkelt billede
def predict_image(model, image_path, class_names, transform):
    
    try:
        #load og preprocess billede
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)
        
        #predict
        with torch.no_grad():
            output = model(img_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = class_names[predicted.item()]
        confidence_value = confidence.item()
        
        return predicted_class, confidence_value, probabilities[0].cpu().numpy()
    
    except Exception as e:
        return None, 0.0, None

#auto_label_directory processer alle billeder i en directory
def auto_label_directory(model, source_dir, output_dir, class_names, min_confidence):
    
    #setup transform (samme som training)
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    
    #statistik tracking
    stats = {
        'total_processed': 0,
        'high_confidence': 0,
        'low_confidence': 0,
        'errors': 0,
        'per_class': defaultdict(lambda: {'correct_folder': 0, 'wrong_folder': 0, 'total': 0})
    }
    
    #lav output directories
    for class_name in class_names:
        high_conf_dir = os.path.join(output_dir, 'high_confidence', class_name)
        low_conf_dir = os.path.join(output_dir, 'low_confidence', class_name)
        os.makedirs(high_conf_dir, exist_ok=True)
        os.makedirs(low_conf_dir, exist_ok=True)
    
    #find alle billeder
    all_images = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                all_images.append(os.path.join(root, file))
    
    print(f"\nProcessing {len(all_images)} billeder...")
    
    #process hvert billede
    for img_path in tqdm(all_images, desc="Auto-labeling"):
        
        stats['total_processed'] += 1
        
        #predict
        predicted_class, confidence, probs = predict_image(model, img_path, class_names, transform)
        
        if predicted_class is None:
            stats['errors'] += 1
            continue
        
        #find original folder (det vi søgte efter)
        original_folder = os.path.basename(os.path.dirname(img_path))
        
        #gem i high eller low confidence folder
        if confidence >= min_confidence:
            dest_dir = os.path.join(output_dir, 'high_confidence', predicted_class)
            stats['high_confidence'] += 1
        else:
            dest_dir = os.path.join(output_dir, 'low_confidence', predicted_class)
            stats['low_confidence'] += 1
        
        #copy billede til destination
        filename = os.path.basename(img_path)
        dest_path = os.path.join(dest_dir, filename)
        
        #tilføj confidence til filename så vi kan se det
        name, ext = os.path.splitext(filename)
        new_filename = f"{name}_conf{int(confidence*100)}{ext}"
        dest_path = os.path.join(dest_dir, new_filename)
        
        shutil.copy2(img_path, dest_path)
        
        #track om det matcher original folder
        stats['per_class'][predicted_class]['total'] += 1
        if original_folder == predicted_class:
            stats['per_class'][predicted_class]['correct_folder'] += 1
        else:
            stats['per_class'][predicted_class]['wrong_folder'] += 1
    
    return stats

#print_statistics printer detaljeret statistik
def print_statistics(stats, class_names):
    
    print("\n" + "=" * 70)
    print("AUTO-LABELING STATISTIK")
    print("=" * 70)
    
    print(f"\nTotal processed: {stats['total_processed']}")
    print(f"High confidence (≥95%): {stats['high_confidence']} ({stats['high_confidence']/stats['total_processed']*100:.1f}%)")
    print(f"Low confidence (<95%): {stats['low_confidence']} ({stats['low_confidence']/stats['total_processed']*100:.1f}%)")
    print(f"Errors: {stats['errors']}")
    
    print(f"\nPer-Class Breakdown:")
    for class_name in class_names:
        class_stats = stats['per_class'][class_name]
        total = class_stats['total']
        if total > 0:
            correct = class_stats['correct_folder']
            wrong = class_stats['wrong_folder']
            print(f"\n  {class_name.upper()}:")
            print(f"    Total labeled as {class_name}: {total}")
            print(f"    Matched search folder: {correct} ({correct/total*100:.1f}%)")
            print(f"    Different from search: {wrong} ({wrong/total*100:.1f}%)")
    
    print("\n" + "=" * 70)
    print("ANBEFALINGER")
    print("=" * 70)
    
    if stats['high_confidence'] > 100:
        print("✅ Du har mange high-confidence billeder!")
        print("   Kør 'python review_and_add.py' for at tilføje dem til træningsdata")
    
    if stats['low_confidence'] > stats['high_confidence']:
        print("⚠️  Mange low-confidence predictions!")
        print("   Din model er måske ikke sikker nok endnu")
        print("   Overvej at træne længere eller med mere data først")
    
    #check for suspicious patterns
    for class_name in class_names:
        class_stats = stats['per_class'][class_name]
        if class_stats['total'] > 0:
            mismatch_rate = class_stats['wrong_folder'] / class_stats['total']
            if mismatch_rate > 0.3:
                print(f"⚠️  {class_name}: {mismatch_rate*100:.0f}% mismatch med search term!")
                print(f"   Det er normalt - DuckDuckGo resultater kan være mixed")

#main function
def main():
    
    print("=" * 70)
    print("AUTO-LABEL DOWNLOADED BILLEDER")
    print("=" * 70)
    
    #check if source dir exists
    if not os.path.exists(SOURCE_DIR):
        print(f"\nFEJL: {SOURCE_DIR} ikke fundet!")
        print("Kør først 'python download_images.py'")
        return
    
    #load model
    print("\nLoader model...")
    model, class_names = load_model(MODEL_PATH)
    if model is None:
        return
    
    print(f"Klasser: {', '.join(class_names)}")
    print(f"Minimum confidence: {MIN_CONFIDENCE*100:.0f}%")
    print(f"Device: {DEVICE}")
    
    #auto-label
    stats = auto_label_directory(
        model=model,
        source_dir=SOURCE_DIR,
        output_dir=OUTPUT_DIR,
        class_names=class_names,
        min_confidence=MIN_CONFIDENCE
    )
    
    #print results
    print_statistics(stats, class_names)
    
    print("\n" + "=" * 70)
    print("Billeder gemt i:")
    print(f"  High confidence: {OUTPUT_DIR}/high_confidence/")
    print(f"  Low confidence:  {OUTPUT_DIR}/low_confidence/")
    print("=" * 70)

if __name__ == '__main__':
    main()


