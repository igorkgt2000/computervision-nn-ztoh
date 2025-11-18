#denne fil evaluerer modellen på valideringsdataet og laver fede visualiseringer af resultaterne

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import os
from tqdm import tqdm

from model import BigCatStripesCNN
from config import *

#load_model_for_testing loader vores trænede model
def load_model_for_testing():
    
    model_path = os.path.join(SAVE_DIR, MODEL_SAVE_NAME)
    
    if not os.path.exists(model_path):
        print(f"Model ikke fundet på {model_path}")
        print(f"Træn først modellen ved at køre train.py")
        return None, None
    
    #loader checkpoint først
    checkpoint = torch.load(model_path, map_location=DEVICE)
    class_names = checkpoint.get('class_names', ['hest', 'lion', 'tiger', 'zebra'])
    
    #laver model med det rigtige antal klasser og loader vægte
    model = BigCatStripesCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()
    
    print(f"Model loaded")
    print(f"Trænet validation accuracy: {checkpoint['valid_acc']:.2f}%")
    
    return model, class_names

#get_test_loader loader validation dataet til testing
def get_test_loader():
    
    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    
    test_dataset = datasets.ImageFolder(root=VALID_DIR, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Test datasæt: {len(test_dataset)} billeder")
    
    return test_loader, test_dataset

#evaluate_model kører modellen på alt test data og samler predictions
def evaluate_model(model, test_loader):
    
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Evaluerer'):
            images = images.to(DEVICE)
            
            outputs = model(images)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    return np.array(all_predictions), np.array(all_labels), np.array(all_probabilities)

#plot_confusion_matrix laver en fed confusion matrix visualization
def plot_confusion_matrix(y_true, y_pred, class_names):
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Antal predictions'})
    plt.title('Confusion Matrix - Hvor ofte modellen tager fejl', fontsize=14, pad=20)
    plt.ylabel('Rigtige labels', fontsize=12)
    plt.xlabel('Predicted labels', fontsize=12)
    plt.tight_layout()
    
    save_path = os.path.join(SAVE_DIR, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix gemt: {save_path}")
    
    plt.show()

#plot_roc_curve laver ROC curve som viser trade-off mellem true positive og false positive
def plot_roc_curve(y_true, y_proba, class_names):
    
    plt.figure(figsize=(10, 8))
    
    #for hver klasse laver vi en ROC curve
    for i in range(len(class_names)):
        #laver binary labels for current klasse
        y_true_binary = (y_true == i).astype(int)
        y_scores = y_proba[:, i]
        
        #beregner ROC curve punkter
        fpr, tpr, _ = roc_curve(y_true_binary, y_scores)
        roc_auc = auc(fpr, tpr)
        
        #plotter
        plt.plot(fpr, tpr, linewidth=2, 
                label=f'{class_names[i]} (AUC = {roc_auc:.2f})')
    
    #plotter diagonal line som er random guessing
    plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random guessing')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Jo højere desto bedre', fontsize=14, pad=20)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(SAVE_DIR, 'roc_curve.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"ROC curve gemt: {save_path}")
    
    plt.show()

#plot_sample_predictions viser nogle sample predictions så vi kan se hvad modellen laver
def plot_sample_predictions(test_dataset, predictions, probabilities, class_names, num_samples=12):
    
    #finder nogle random samples
    indices = np.random.choice(len(test_dataset), min(num_samples, len(test_dataset)), replace=False)
    
    #beregner grid størrelse
    cols = 4
    rows = (num_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows*3))
    axes = axes.flatten() if num_samples > 1 else [axes]
    
    for idx, ax in enumerate(axes):
        if idx < len(indices):
            sample_idx = indices[idx]
            image, true_label = test_dataset[sample_idx]
            pred_label = predictions[sample_idx]
            prob = probabilities[sample_idx]
            
            #denormaliserer billedet så det ser normalt ud
            image = image.numpy().transpose((1, 2, 0))
            mean = np.array(MEAN)
            std = np.array(STD)
            image = std * image + mean
            image = np.clip(image, 0, 1)
            
            #viser billedet
            ax.imshow(image)
            
            #sætter farve baseret på om prediction er korrekt
            color = 'green' if pred_label == true_label else 'red'
            
            #title med prediction info
            title = f'True: {class_names[true_label]}\n'
            title += f'Pred: {class_names[pred_label]} ({prob[pred_label]*100:.1f}%)'
            ax.set_title(title, color=color, fontsize=10, fontweight='bold')
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.suptitle('Sample Predictions (Grøn=korrekt, Rød=forkert)', fontsize=14, y=1.00)
    plt.tight_layout()
    
    save_path = os.path.join(SAVE_DIR, 'sample_predictions.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Sample predictions gemt: {save_path}")
    
    plt.show()

#plot_class_distribution viser fordelingen af predictions vs rigtige labels
def plot_class_distribution(y_true, y_pred, class_names):
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    #rigtige labels distribution
    unique, counts = np.unique(y_true, return_counts=True)
    ax1.bar([class_names[i] for i in unique], counts, color='skyblue', edgecolor='black')
    ax1.set_title('Rigtige Labels Distribution', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Antal', fontsize=10)
    ax1.grid(axis='y', alpha=0.3)
    
    #predicted labels distribution
    unique, counts = np.unique(y_pred, return_counts=True)
    ax2.bar([class_names[i] for i in unique], counts, color='lightcoral', edgecolor='black')
    ax2.set_title('Predicted Labels Distribution', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Antal', fontsize=10)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(SAVE_DIR, 'class_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Class distribution gemt: {save_path}")
    
    plt.show()

#main funktion der kører hele evaluationen
def main():
    
    print("Starter model evaluering\n")
    
    #loader model
    model, class_names = load_model_for_testing()
    if model is None:
        return
    
    #loader test data
    test_loader, test_dataset = get_test_loader()
    
    #evaluerer modellen
    print("\nKører predictions på test data...")
    predictions, labels, probabilities = evaluate_model(model, test_loader)
    
    #beregner accuracy
    accuracy = 100.0 * np.sum(predictions == labels) / len(labels)
    print(f"\nTest Accuracy: {accuracy:.2f}%")
    
    #printer classification report med precision, recall, f1-score
    print("\nClassification Report:")
    print(classification_report(labels, predictions, target_names=class_names, digits=4))
    
    #laver visualiseringer
    print("\nLaver visualiseringer...")
    plot_confusion_matrix(labels, predictions, class_names)
    plot_roc_curve(labels, probabilities, class_names)
    plot_class_distribution(labels, predictions, class_names)
    plot_sample_predictions(test_dataset, predictions, probabilities, class_names)
    
    print("\nEvaluering færdig - Check resultat mappen for grafer")

if __name__ == '__main__':
    main()
