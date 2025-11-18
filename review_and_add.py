#dette script lader dig review auto-labeled billeder og tilføje dem til træningsdata hvis de ser gode ud

import os
import shutil
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from collections import defaultdict

#settings
AUTO_LABELED_DIR = 'datasets/experimental_dataset/auto_labeled/high_confidence'  #hvor auto-labeled billeder er
TRAIN_DIR = 'datasets/træning'  #hvor træningsdata skal hen
MIN_SAMPLES_TO_REVIEW = 10  #minimum antal at se per klasse

#show_sample_images viser sample billeder fra hver klasse
def show_sample_images(class_name, image_dir, num_samples=9):
    
    #find alle billeder
    image_files = []
    for file in os.listdir(image_dir):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_files.append(os.path.join(image_dir, file))
    
    if not image_files:
        return
    
    #sample random billeder
    import random
    samples = random.sample(image_files, min(num_samples, len(image_files)))
    
    #vis i grid
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    fig.suptitle(f"Sample billeder for: {class_name.upper()}", fontsize=16)
    
    for idx, (ax, img_path) in enumerate(zip(axes.flat, samples)):
        img = Image.open(img_path)
        ax.imshow(img)
        
        #extract confidence fra filename
        filename = os.path.basename(img_path)
        if 'conf' in filename:
            conf_str = filename.split('conf')[1].split('.')[0]
            conf = int(conf_str)
            ax.set_title(f"Confidence: {conf}%", fontsize=10)
        
        ax.axis('off')
    
    #hide empty subplots
    for idx in range(len(samples), 9):
        axes.flat[idx].axis('off')
    
    plt.tight_layout()
    plt.show()

#count_existing_images tæller hvor mange billeder vi allerede har
def count_existing_images(train_dir):
    
    counts = defaultdict(int)
    
    for class_name in os.listdir(train_dir):
        class_dir = os.path.join(train_dir, class_name)
        if os.path.isdir(class_dir):
            counts[class_name] = len([f for f in os.listdir(class_dir) 
                                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    return counts

#add_images_to_training kopierer billeder til træningsdata
def add_images_to_training(source_dir, dest_dir, max_to_add=None):
    
    #find alle billeder
    image_files = [f for f in os.listdir(source_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if max_to_add:
        image_files = image_files[:max_to_add]
    
    #copy til destination
    copied = 0
    for filename in image_files:
        source_path = os.path.join(source_dir, filename)
        dest_path = os.path.join(dest_dir, filename)
        
        #skip if already exists
        if os.path.exists(dest_path):
            continue
        
        shutil.copy2(source_path, dest_path)
        copied += 1
    
    return copied

#main function
def main():
    
    print("=" * 70)
    print("REVIEW OG TILFØJ AUTO-LABELED BILLEDER")
    print("=" * 70)
    
    #check if auto-labeled dir exists
    if not os.path.exists(AUTO_LABELED_DIR):
        print(f"\nFEJL: {AUTO_LABELED_DIR} ikke fundet!")
        print("Kør først 'python auto_label.py'")
        return
    
    #count existing images
    existing_counts = count_existing_images(TRAIN_DIR)
    
    print(f"\nNuværende træningsdata:")
    for class_name, count in sorted(existing_counts.items()):
        print(f"  {class_name}: {count} billeder")
    
    #find auto-labeled classes
    auto_labeled_classes = [d for d in os.listdir(AUTO_LABELED_DIR) 
                           if os.path.isdir(os.path.join(AUTO_LABELED_DIR, d))]
    
    print(f"\nAuto-labeled klasser fundet: {', '.join(auto_labeled_classes)}")
    
    #process hver klasse
    total_added = 0
    
    for class_name in sorted(auto_labeled_classes):
        
        source_dir = os.path.join(AUTO_LABELED_DIR, class_name)
        dest_dir = os.path.join(TRAIN_DIR, class_name)
        
        #count available
        available = len([f for f in os.listdir(source_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        if available == 0:
            continue
        
        print("\n" + "=" * 70)
        print(f"KLASSE: {class_name.upper()}")
        print("=" * 70)
        print(f"Nuværende i træning: {existing_counts.get(class_name, 0)}")
        print(f"Auto-labeled tilgængelige: {available}")
        
        #show samples
        print(f"\nViser {min(9, available)} sample billeder...")
        show_sample_images(class_name, source_dir)
        
        #ask user
        while True:
            response = input(f"\nHvor mange vil du tilføje til træningsdata? (0-{available}, eller 'skip'): ").strip().lower()
            
            if response == 'skip':
                print("Skipped.")
                break
            
            try:
                num_to_add = int(response)
                if 0 <= num_to_add <= available:
                    
                    if num_to_add == 0:
                        print("Ingen tilføjet.")
                        break
                    
                    #add images
                    os.makedirs(dest_dir, exist_ok=True)
                    added = add_images_to_training(source_dir, dest_dir, max_to_add=num_to_add)
                    
                    print(f"✅ Tilføjet {added} billeder til {class_name} træningsdata!")
                    total_added += added
                    break
                else:
                    print(f"Indtast et tal mellem 0 og {available}")
            
            except ValueError:
                print("Indtast et tal eller 'skip'")
    
    #summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total billeder tilføjet: {total_added}")
    
    if total_added > 0:
        print(f"\nNy træningsdata fordeling:")
        new_counts = count_existing_images(TRAIN_DIR)
        for class_name, count in sorted(new_counts.items()):
            change = count - existing_counts.get(class_name, 0)
            if change > 0:
                print(f"  {class_name}: {count} billeder (+{change})")
            else:
                print(f"  {class_name}: {count} billeder")
        
        print(f"\nNæste step:")
        print("  Træn model igen med det udvidede dataset:")
        print("  python train.py")
    else:
        print("\nIngen billeder tilføjet.")
    
    print("=" * 70)

if __name__ == '__main__':
    main()


