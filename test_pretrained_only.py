#dette script tester pretrained ImageNet vægte direkte på vores test set uden nogen fine-tuning

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm

#importer config
from config import *

def test_pretrained_model():
    print("Tester pretrained ResNet18 (uden fine-tuning) på test set")
    print(f"Device: {DEVICE}")
    
    #loader test data med samme transforms som validation (ingen augmentation)
    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    
    test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"\nTest datasæt:")
    print(f"   Billeder: {len(test_dataset)}")
    print(f"   Klasser: {test_dataset.classes}")
    
    #loader pretrained ResNet18
    print("\nLoader pretrained ResNet18 (ImageNet vægte)...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    #udskift sidste lag med tilfældige vægte for vores 4 klasser
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(test_dataset.classes))
    
    model = model.to(DEVICE)
    model.eval()
    
    print("VIGTIGT: Kun feature extractor er pretrained, classifier head er tilfældige vægte!\n")
    
    #test model
    correct = 0
    total = 0
    class_correct = {name: 0 for name in test_dataset.classes}
    class_total = {name: 0 for name in test_dataset.classes}
    confusion_pairs = {}
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing pretrained model')
        
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            #per-class stats
            for i in range(len(labels)):
                true_label = labels[i].item()
                pred_label = predicted[i].item()
                true_class = test_dataset.classes[true_label]
                pred_class = test_dataset.classes[pred_label]
                
                class_total[true_class] += 1
                if true_label == pred_label:
                    class_correct[true_class] += 1
                else:
                    pair = f"{true_class} -> {pred_class}"
                    confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
            
            #opdater progress bar
            pbar.set_postfix({'acc': f'{100.*correct/total:.2f}%'})
    
    #beregn og print resultater
    overall_accuracy = 100. * correct / total
    
    print("\n" + "="*70)
    print("RESULTATER - PRETRAINED WEIGHTS (UDEN FINE-TUNING)")
    print("="*70)
    print(f"\nOverall accuracy: {overall_accuracy:.2f}%")
    print(f"Correct: {correct}/{total}")
    
    print("\nPer-class accuracy:")
    for class_name in test_dataset.classes:
        acc = (class_correct[class_name] / class_total[class_name] * 100) if class_total[class_name] > 0 else 0
        print(f"   {class_name}: {acc:.2f}% ({class_correct[class_name]}/{class_total[class_name]})")
    
    if confusion_pairs:
        sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:5]
        print("\nTop 5 confusions:")
        for pair, count in sorted_pairs:
            print(f"   {pair}: {count} times")
    
    print("\n" + "="*70)
    
    return overall_accuracy

if __name__ == '__main__':
    test_pretrained_model()

