#dette script generere en detaljeret evaluerings rapport som viser hvad modellen prædicerede rigtigt og forkert, hvilke config indstillinger der blev brugt, og giver forslag til forbedringer

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import json
from datetime import datetime
from collections import defaultdict
import numpy as np
from PIL import Image
import shutil

from model import BigCatStripesCNN
from config import *

#wandb til experiment tracking (kun hvis USE_WANDB er True i config)
if USE_WANDB:
    import wandb
    os.environ['WANDB_API_KEY'] = WANDB_API_KEY

#load_model_and_config loader modellen og config indstillingerne fra checkpoint
def load_model_and_config(model_path):
    
    if not os.path.exists(model_path):
        print(f"Model ikke fundet: {model_path}")
        return None, None, None
    
    #loader checkpoint
    checkpoint = torch.load(model_path, map_location=DEVICE)
    class_names = checkpoint.get('class_names', ['hest', 'lion', 'tiger', 'zebra'])
    
    #bygger model
    model = BigCatStripesCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()
    
    print(f"Model loaded fra epoch {checkpoint['epoch']}")
    print(f"Validation accuracy fra træning: {checkpoint['valid_acc']:.2f}%")
    
    return model, class_names, checkpoint

#get_config_summary laver en tekst summary af alle config indstillinger
def get_config_summary():
    config_dict = {
        'Model Arkitektur': MODEL_TYPE,
        'Batch Size': BATCH_SIZE,
        'Epochs': NUM_EPOCHS,
        'Learning Rate': LEARNING_RATE,
        'Weight Decay': WEIGHT_DECAY,
        'LR Scheduler': LR_SCHEDULER,
        'LR Patience': LR_PATRIENCE,
        'LR Factor': LR_FACTOR,
        'Image Size': IMAGE_SIZE,
        'Random Horizontal Flip': RANDOM_HORIZONTAL_FLIP,
        'Random Rotation': RANDOM_ROTATION,
        'Color Jitter Brightness': COLOR_JITTER_BRIGHTNESS,
        'Color Jitter Contrast': COLOR_JITTER_CONTRAST,
        'Color Jitter Saturation': COLOR_JITTER_SATURATION,
        'Device': DEVICE,
        'Random Seed': RANDOM_SEED
    }
    return config_dict

#evaluate_detailed kører gennem validation data og tracker hver eneste prediction
def evaluate_detailed(model, dataloader, class_names):
    
    model.eval()
    
    #tracker for alle predictions
    predictions = []
    correct_predictions = []
    incorrect_predictions = []
    
    #class-specific metrics
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    class_predictions = defaultdict(list)
    
    #confusion tracking
    confusion_details = defaultdict(lambda: defaultdict(list))
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            #går gennem hver billede i batchen
            for i in range(images.size(0)):
                true_label = labels[i].item()
                pred_label = predicted[i].item()
                probs = probabilities[i].cpu().numpy()
                
                #beregn confidence
                confidence = probs[pred_label] * 100
                true_class_prob = probs[true_label] * 100
                
                prediction_info = {
                    'batch_idx': batch_idx,
                    'image_idx': i,
                    'true_class': class_names[true_label],
                    'predicted_class': class_names[pred_label],
                    'confidence': confidence,
                    'true_class_confidence': true_class_prob,
                    'all_probabilities': {class_names[j]: float(probs[j] * 100) for j in range(len(class_names))},
                    'correct': true_label == pred_label
                }
                
                predictions.append(prediction_info)
                
                #opdater class metrics
                class_total[class_names[true_label]] += 1
                class_predictions[class_names[true_label]].append(prediction_info)
                
                if true_label == pred_label:
                    class_correct[class_names[true_label]] += 1
                    correct_predictions.append(prediction_info)
                else:
                    incorrect_predictions.append(prediction_info)
                    confusion_details[class_names[true_label]][class_names[pred_label]].append(prediction_info)
    
    return predictions, correct_predictions, incorrect_predictions, class_correct, class_total, class_predictions, confusion_details

#analyze_mistakes finder patterns i fejlene modellen laver
def analyze_mistakes(incorrect_predictions, class_names):
    
    analysis = {
        'total_mistakes': len(incorrect_predictions),
        'by_true_class': defaultdict(list),
        'by_predicted_class': defaultdict(list),
        'low_confidence_mistakes': [],
        'high_confidence_mistakes': [],
        'confusion_pairs': defaultdict(int)
    }
    
    for pred in incorrect_predictions:
        analysis['by_true_class'][pred['true_class']].append(pred)
        analysis['by_predicted_class'][pred['predicted_class']].append(pred)
        
        #track confusion pairs
        pair = f"{pred['true_class']} -> {pred['predicted_class']}"
        analysis['confusion_pairs'][pair] += 1
        
        #kategoriser efter confidence
        if pred['confidence'] < 50:
            analysis['low_confidence_mistakes'].append(pred)
        else:
            analysis['high_confidence_mistakes'].append(pred)
    
    return analysis

#generate_hypotheses laver hypoteser baseret på fejl patterns
def generate_hypotheses(analysis, class_correct, class_total, config, total_incorrect):
    
    hypotheses = []
    
    #hypotese 1: klasser med lav accuracy
    for class_name in class_total.keys():
        accuracy = (class_correct[class_name] / class_total[class_name] * 100) if class_total[class_name] > 0 else 0
        if accuracy < 70:
            hypotheses.append({
                'problem': f"Lav accuracy for {class_name} ({accuracy:.1f}%)",
                'possible_causes': [
                    f"For få træningsbilleder af {class_name}",
                    f"Træningsdata for {class_name} er ikke diverse nok",
                    f"Billeder af {class_name} har dårlig kvalitet eller er confusing"
                ],
                'suggestions': [
                    f"Tilføj flere træningsbilleder af {class_name}",
                    f"Tjek om {class_name} billeder indeholder noise eller mislabels",
                    "Overvej at øge epochs for at give modellen mere træningstid"
                ]
            })
    
    #hypotese 2: confusion mellem specifikke par
    top_confusions = sorted(analysis['confusion_pairs'].items(), key=lambda x: x[1], reverse=True)[:3]
    for confusion_pair, count in top_confusions:
        if count >= 2:
            true_class, pred_class = confusion_pair.split(' -> ')
            hypotheses.append({
                'problem': f"Model forveksler {true_class} med {pred_class} ({count} gange)",
                'possible_causes': [
                    f"{true_class} og {pred_class} har visuelle ligheder",
                    f"Data augmentation fjerner vigtige features der skelner {true_class} fra {pred_class}",
                    "Model fokuserer på forkerte features"
                ],
                'suggestions': []
            })
            
            #specifikke forslag baseret på dyrene
            if (true_class == 'tiger' and pred_class == 'zebra') or (true_class == 'zebra' and pred_class == 'tiger'):
                hypotheses[-1]['suggestions'].extend([
                    "Reducer COLOR_JITTER_SATURATION yderligere (nuværende: {}) - farve er key til at skelne tiger (orange) fra zebra (hvid)".format(config.get('Color Jitter Saturation')),
                    "Øg IMAGE_SIZE for at fange flere detaljer i striber mønsteret",
                    "Tilføj flere close-up billeder af ansigter hvor farven er tydelig"
                ])
            elif (true_class == 'lion' and pred_class == 'tiger') or (true_class == 'tiger' and pred_class == 'lion'):
                hypotheses[-1]['suggestions'].extend([
                    "Model har svært ved store katte - fokuser på at træne på striber vs ingen striber",
                    "Tilføj flere billeder med tydeligt stribe-mønster for tiger",
                    "Reducer RANDOM_ROTATION (nuværende: {}) så stribe orientering bevares".format(config.get('Random Rotation'))
                ])
            elif (true_class == 'hest' and pred_class == 'zebra') or (true_class == 'zebra' and pred_class == 'hest'):
                hypotheses[-1]['suggestions'].extend([
                    "Focus på stribe pattern - zebra har striber, hest har ikke",
                    "Tilføj flere hest billeder med tydelig ensfarvet pels",
                    "Reducer augmentation der kan skabe fake striber"
                ])
            else:
                hypotheses[-1]['suggestions'].append("Tilføj flere træningsbilleder der viser distinkte features mellem disse to klasser")
    
    #hypotese 3: high confidence mistakes
    if len(analysis['high_confidence_mistakes']) > len(analysis['low_confidence_mistakes']) and total_incorrect > 0:
        hypotheses.append({
            'problem': f"Mange high-confidence fejl ({len(analysis['high_confidence_mistakes'])} stk) - modellen er overbevist men forkert",
            'possible_causes': [
                "Modellen har lært forkerte patterns eller shortcuts",
                "Overfitting på træningsdata",
                "Mislabeled data i træningssættet"
            ],
            'suggestions': [
                "Tjek træningsdata for mislabels",
                "Øg WEIGHT_DECAY (nuværende: {}) for at reducere overfitting".format(config.get('Weight Decay')),
                "Reducer NUM_EPOCHS hvis validation accuracy falder over tid",
                "Tilføj mere Dropout i model arkitekturen"
            ]
        })
    
    #hypotese 4: generelt lav confidence
    avg_confidence = np.mean([p['confidence'] for p in analysis['low_confidence_mistakes']]) if analysis['low_confidence_mistakes'] else 0
    if total_incorrect > 0 and len(analysis['low_confidence_mistakes']) > total_incorrect * 0.3 and avg_confidence < 40:
        hypotheses.append({
            'problem': f"Mange low-confidence mistakes - modellen er usikker",
            'possible_causes': [
                "Modellen er undertrænet",
                "Learning rate er for høj eller lav",
                "Billede kvalitet er dårlig eller inkonsistent"
            ],
            'suggestions': [
                "Øg NUM_EPOCHS (nuværende: {}) for mere træningstid".format(config.get('Epochs')),
                "Juster LEARNING_RATE (nuværende: {}) - prøv både højere og lavere værdier".format(config.get('Learning Rate')),
                "Tjek om validation billeder er konsistente i kvalitet",
                "Reducer LR_FACTOR (nuværende: {}) for mere gradvis læring".format(config.get('LR Factor'))
            ]
        })
    
    return hypotheses

#get_next_version_number finder næste tilgængelige version nummer
def get_next_version_number():
    version = 1
    while True:
        filename = f'conf.v{version}.md'
        filepath = os.path.join(SAVE_DIR, filename)
        if not os.path.exists(filepath):
            return version
        version += 1

#generate_markdown_report skriver en komplet markdown rapport
def generate_markdown_report(predictions, correct_predictions, incorrect_predictions, 
                             class_correct, class_total, class_predictions, 
                             confusion_details, config, checkpoint, class_names):
    
    version = get_next_version_number()
    report_path = os.path.join(SAVE_DIR, f'conf.v{version}.md')
    
    #analyze mistakes
    analysis = analyze_mistakes(incorrect_predictions, class_names)
    hypotheses = generate_hypotheses(analysis, class_correct, class_total, config, len(incorrect_predictions))
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# 📊 Model Evaluerings Rapport - Version {version}\n\n")
        f.write(f"**Genereret:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Fil:** conf.v{version}.md\n\n")
        f.write("---\n\n")
        
        #model info
        f.write("## 🤖 Model Information\n\n")
        f.write(f"- **Model Type:** {config['Model Arkitektur']}\n")
        f.write(f"- **Trænet til Epoch:** {checkpoint['epoch']}\n")
        f.write(f"- **Training Accuracy:** {checkpoint.get('train_acc', 'N/A'):.2f}%\n")
        f.write(f"- **Validation Accuracy (fra træning):** {checkpoint['valid_acc']:.2f}%\n")
        f.write(f"- **Model Path:** {MODEL_SAVE_NAME}\n\n")
        
        #config settings
        f.write("## ⚙️ Configuration Indstillinger\n\n")
        f.write("Disse indstillinger blev brugt til at træne modellen:\n\n")
        f.write("```\n")
        for key, value in config.items():
            f.write(f"{key:30} = {value}\n")
        f.write("```\n\n")
        
        #overall metrics
        f.write("## 📈 Overall Performance\n\n")
        total_predictions = len(predictions)
        total_correct = len(correct_predictions)
        total_incorrect = len(incorrect_predictions)
        overall_accuracy = (total_correct / total_predictions * 100) if total_predictions > 0 else 0
        
        f.write(f"- **Total Predictions:** {total_predictions}\n")
        f.write(f"- **Correct:** {total_correct} ({overall_accuracy:.2f}%)\n")
        f.write(f"- **Incorrect:** {total_incorrect} ({100-overall_accuracy:.2f}%)\n\n")
        
        #per-class performance
        f.write("## 🎯 Per-Class Performance\n\n")
        f.write("| Klasse | Correct | Total | Accuracy |\n")
        f.write("|--------|---------|-------|----------|\n")
        for class_name in sorted(class_names):
            correct = class_correct[class_name]
            total = class_total[class_name]
            acc = (correct / total * 100) if total > 0 else 0
            f.write(f"| {class_name:6} | {correct:7} | {total:5} | {acc:7.2f}% |\n")
        f.write("\n")
        
        #confusion matrix
        f.write("## 🔀 Confusion Matrix Details\n\n")
        f.write("Hvor går det galt? Hvad forveksler modellen med hvad?\n\n")
        for true_class in sorted(class_names):
            if true_class in confusion_details and confusion_details[true_class]:
                f.write(f"### {true_class.upper()}\n\n")
                for pred_class, mistakes in confusion_details[true_class].items():
                    f.write(f"- **Forvekslet med {pred_class}:** {len(mistakes)} gange\n")
                    avg_conf = np.mean([m['confidence'] for m in mistakes])
                    f.write(f"  - Gennemsnitlig confidence: {avg_conf:.1f}%\n")
                    f.write(f"  - Eksempler:\n")
                    for mistake in mistakes[:3]:
                        f.write(f"    - Batch {mistake['batch_idx']}, Image {mistake['image_idx']}: ")
                        f.write(f"{mistake['confidence']:.1f}% confident det var {pred_class} ")
                        f.write(f"(faktisk: {true_class})\n")
                f.write("\n")
        
        #detailed mistake analysis
        f.write("## 🔍 Detaljeret Fejl Analyse\n\n")
        
        f.write(f"### Total Fejl: {analysis['total_mistakes']}\n\n")
        
        #confusion pairs ranking
        f.write("#### Top Confusion Pairs\n\n")
        f.write("Hvilke klasse-par forveksler modellen mest?\n\n")
        top_confusions = sorted(analysis['confusion_pairs'].items(), key=lambda x: x[1], reverse=True)
        for pair, count in top_confusions[:5]:
            percentage = (count / total_incorrect * 100) if total_incorrect > 0 else 0
            f.write(f"- **{pair}:** {count} gange ({percentage:.1f}% af alle fejl)\n")
        f.write("\n")
        
        #confidence analysis
        f.write("#### Confidence Analysis\n\n")
        f.write(f"- **Low Confidence Mistakes (<50%):** {len(analysis['low_confidence_mistakes'])}\n")
        if analysis['low_confidence_mistakes']:
            avg_low = np.mean([p['confidence'] for p in analysis['low_confidence_mistakes']])
            f.write(f"  - Gennemsnitlig confidence: {avg_low:.1f}%\n")
            f.write(f"  - Betyder: Modellen er usikker og gætter\n")
        
        f.write(f"- **High Confidence Mistakes (>50%):** {len(analysis['high_confidence_mistakes'])}\n")
        if analysis['high_confidence_mistakes']:
            avg_high = np.mean([p['confidence'] for p in analysis['high_confidence_mistakes']])
            f.write(f"  - Gennemsnitlig confidence: {avg_high:.1f}%\n")
            f.write(f"  - Betyder: Modellen er overbevist men tager fejl (værre problem!)\n")
        f.write("\n")
        
        #worst mistakes
        f.write("#### Værste Mistakes (Højest Confidence)\n\n")
        worst = sorted(incorrect_predictions, key=lambda x: x['confidence'], reverse=True)[:10]
        for i, mistake in enumerate(worst, 1):
            f.write(f"{i}. **{mistake['confidence']:.1f}% confident** det var {mistake['predicted_class']}, ")
            f.write(f"men det var faktisk {mistake['true_class']}\n")
            f.write(f"   - True class havde kun {mistake['true_class_confidence']:.1f}% probability\n")
        f.write("\n")
        
        #hypotheses and suggestions
        f.write("## 💡 Hypoteser og Forbedringsforslag\n\n")
        f.write("Baseret på fejl patterns, her er mulige årsager og forslag til hvordan man kan forbedre modellen:\n\n")
        
        for i, hyp in enumerate(hypotheses, 1):
            f.write(f"### Hypotese {i}: {hyp['problem']}\n\n")
            
            f.write("**Mulige Årsager:**\n")
            for cause in hyp['possible_causes']:
                f.write(f"- {cause}\n")
            f.write("\n")
            
            if hyp['suggestions']:
                f.write("**Forslag til Forbedring:**\n")
                for suggestion in hyp['suggestions']:
                    f.write(f"- {suggestion}\n")
                f.write("\n")
        
        #action items
        f.write("## ✅ Action Items (Prioriteret)\n\n")
        f.write("Baseret på analysen, her er konkrete steps du kan tage:\n\n")
        
        #prioritize based on biggest problems
        actions = []
        
        #find worst performing class
        worst_class = min(class_names, key=lambda c: (class_correct[c] / class_total[c] * 100) if class_total[c] > 0 else 100)
        worst_acc = (class_correct[worst_class] / class_total[worst_class] * 100) if class_total[worst_class] > 0 else 0
        if worst_acc < 80:
            actions.append(f"**PRIORITET 1:** Forbedre {worst_class} accuracy ({worst_acc:.1f}%) - tilføj flere træningsbilleder eller tjek data kvalitet")
        
        #find biggest confusion
        if top_confusions:
            top_pair, top_count = top_confusions[0]
            if top_count >= 2:
                actions.append(f"**PRIORITET 2:** Reducer confusion mellem {top_pair} ({top_count} fejl) - se hypoteser ovenfor for specifikke forslag")
        
        #high confidence mistakes
        if len(analysis['high_confidence_mistakes']) > total_incorrect * 0.4:
            actions.append(f"**PRIORITET 3:** For mange high-confidence fejl - tjek for mislabels i data og overvej at øge weight decay")
        
        #general improvements
        if overall_accuracy < 85:
            actions.append("**PRIORITET 4:** Overall accuracy under 85% - overvej at træne længere (øg epochs) eller justere learning rate")
        
        for action in actions:
            f.write(f"{action}\n\n")
        
        if not actions:
            f.write("Modellen performer godt! Små justeringer kan stadig hjælpe:\n")
            f.write("- Fine-tune color jitter settings for bedre farve detection\n")
            f.write("- Tilføj flere træningsbilleder for mere robust model\n\n")
        
        f.write("---\n\n")
        f.write("*Rapport genereret automatisk af evaluate.py*\n")
    
    print(f"\nRapport gemt til: {report_path}")
    print(f"Version: conf.v{version}.md")
    return report_path, version

#main function
def main():
    print("=" * 70)
    print("MODEL EVALUATION & RAPPORT GENERATOR")
    print("=" * 70)
    
    #check if model exists
    model_path = os.path.join(SAVE_DIR, MODEL_SAVE_NAME)
    if not os.path.exists(model_path):
        print(f"\nFEJL: Model ikke fundet på {model_path}")
        print("Træn først en model med train.py")
        return
    
    #load model
    print("\nLoader model...")
    model, class_names, checkpoint = load_model_and_config(model_path)
    if model is None:
        return
    
    #get config
    config = get_config_summary()
    
    #setup validation data
    print("\nLoader validation data...")
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    
    valid_dataset = datasets.ImageFolder(VALID_DIR, transform=transform)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Validation samples: {len(valid_dataset)}")
    
    #evaluate
    print("\nEvaluerer model på validation data...")
    print("Dette kan tage et øjeblik...")
    
    predictions, correct_predictions, incorrect_predictions, class_correct, class_total, class_predictions, confusion_details = evaluate_detailed(
        model, valid_loader, class_names
    )
    
    #generate report
    print("\nGenererer detaljeret rapport...")
    report_path, version = generate_markdown_report(
        predictions, correct_predictions, incorrect_predictions,
        class_correct, class_total, class_predictions,
        confusion_details, config, checkpoint, class_names
    )
    
    #log til wandb hvis enabled
    if USE_WANDB:
        #initialize wandb for evaluation
        wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            job_type='evaluation',
            name=f'eval-v{version}',
            config=config
        )
        
        #log overall metrics
        overall_accuracy = len(correct_predictions)/len(predictions)*100
        wandb.log({
            'eval/overall_accuracy': overall_accuracy,
            'eval/total_predictions': len(predictions),
            'eval/correct': len(correct_predictions),
            'eval/incorrect': len(incorrect_predictions)
        })
        
        #log per-class accuracy
        for class_name in class_names:
            acc = (class_correct[class_name] / class_total[class_name] * 100) if class_total[class_name] > 0 else 0
            wandb.log({
                f'eval/class_accuracy/{class_name}': acc,
                f'eval/class_total/{class_name}': class_total[class_name],
                f'eval/class_correct/{class_name}': class_correct[class_name]
            })
        
        #create confusion matrix for wandb
        confusion_matrix = np.zeros((len(class_names), len(class_names)))
        for pred in predictions:
            true_idx = class_names.index(pred['true_class'])
            pred_idx = class_names.index(pred['predicted_class'])
            confusion_matrix[true_idx][pred_idx] += 1
        
        wandb.log({
            "eval/confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=[class_names.index(p['true_class']) for p in predictions],
                preds=[class_names.index(p['predicted_class']) for p in predictions],
                class_names=class_names
            )
        })
        
        #upload rapport til wandb
        wandb.save(report_path)
        
        wandb.finish()
        print(f"Evaluation logged til wandb")
    
    #print summary
    print("\n" + "=" * 70)
    print(f"EVALUERING FÆRDIG - conf.v{version}.md")
    print("=" * 70)
    print(f"Accuracy: {len(correct_predictions)/len(predictions)*100:.2f}% ({len(correct_predictions)}/{len(predictions)})")
    print(f"Rapport: {report_path}")
    print("=" * 70)

if __name__ == '__main__':
    main()

