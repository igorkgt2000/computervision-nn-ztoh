# Training script that trains the model on the dataset and saves the finished model for later use

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import time
from tqdm import tqdm
import numpy as np

# Import our model and config
from model import BigCatStripesCNN
from config import *

# Wandb for experiment tracking (only if USE_WANDB is True in config)
if USE_WANDB:
    import wandb
    os.environ['WANDB_API_KEY'] = WANDB_API_KEY

# seed_everything sets random seed for everything so we can reproduce results
# This is really useful when debugging or comparing models
def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# warmup_lr calculates learning rate during warmup period - gradually increases LR from very low to target LR
def warmup_lr(epoch, warmup_epochs, start_lr, target_lr):
    if epoch < warmup_epochs:
        # Linear interpolation from start_lr to target_lr
        return start_lr + (target_lr - start_lr) * (epoch / warmup_epochs)
    else:
        return target_lr

# get_data_loaders loads our images and applies data augmentation, returns train and validation loaders
def get_data_loaders():
    
    #train_transform er alle de transformationer vi gør på træningsbillederne, vi bruger data augmentation for at få modellen til at generalisere bedre
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), #resizer til det vi har sat i config
        transforms.RandomHorizontalFlip(p=RANDOM_HORIZONTAL_FLIP), #vender billedet 50% af tiden, dyr kan kigge begge veje
        transforms.RandomRotation(degrees=RANDOM_ROTATION), #roterer lidt så modellen lærer at genkende dyr fra forskellige vinkler
        transforms.ColorJitter(brightness=COLOR_JITTER_BRIGHTNESS, 
                             contrast=COLOR_JITTER_CONTRAST,
                             saturation=COLOR_JITTER_SATURATION), #ændrer farver lidt så modellen ikke bliver for afhængig af præcise farver
        transforms.ToTensor(), #gør billedet om til tensor så pytorch kan arbejde med det
        transforms.Normalize(mean=MEAN, std=STD) #normaliserer med imagenet værdier fordi vores resnet er trænet på det
    ])
    
    #valid_transform er for valideringsbilleder, her laver vi INGEN augmentation fordi vi vil teste på rigtige uændrede billeder
    valid_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    
    #ImageFolder loader automatisk billeder fra mapper hvor hver undermappe er en klasse, mega smooth
    train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
    valid_dataset = datasets.ImageFolder(root=VALID_DIR, transform=valid_transform)
    
    #test dataset for final evaluation (using same transform as validation - no augmentation)
    test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=valid_transform) if os.path.exists(TEST_DIR) else None
    
    #DataLoader wrapper datasættet og giver os batches, shuffle=True på train betyder at rækkefølgen er random hver epoch
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True) if test_dataset else None
    
    #printer info så vi ved hvad der sker
    print(f"\nDatasæt loaded:")
    print(f"   Træning: {len(train_dataset)} billeder")
    print(f"   Validering: {len(valid_dataset)} billeder")
    if test_dataset:
        print(f"   Test: {len(test_dataset)} billeder")
    print(f"   Klasser: {train_dataset.classes}")
    print(f"   Batch size: {BATCH_SIZE}")
    
    return train_loader, valid_loader, train_dataset.classes, test_loader

#train_one_epoch træner modellen gennem hele datasættet en gang
def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    
    model.train() #sætter model i train mode så dropout og batchnorm virker ordentligt
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    #tqdm laver en fed progressbar så jeg ikke dør af kedsomhed mens den træner
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{NUM_EPOCHS} [Train]')
    
    for batch_idx, (images, labels) in enumerate(pbar):
        
        #flytter data til GPU hvis vi har en
        images, labels = images.to(device), labels.to(device)
        
        #nulstiller gradients fra sidste batch, super vigtigt ellers summerer de op
        optimizer.zero_grad()
        
        #forward pass - sender billeder gennem netværket
        outputs = model(images)
        
        #beregner loss mellem predictions og rigtige labels
        loss = criterion(outputs, labels)
        
        #backward pass - beregner gradients
        loss.backward()
        
        #opdaterer vægtene baseret på gradients
        optimizer.step()
        
        #statistik for at tracke performance
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        #opdaterer progressbar med current stats
        if batch_idx % PRINT_FREQUENCY == 0:
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.3f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

#validate checker hvor god modellen er på data den ikke har set før
def validate(model, valid_loader, criterion, device):
    
    model.eval() #eval mode slukker dropout og batchnorm updates
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    #torch.no_grad() betyder at vi ikke beregner gradients, sparer memory og er hurtigere
    with torch.no_grad():
        pbar = tqdm(valid_loader, desc='[Validation]')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.3f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(valid_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

#final_evaluation kører detaljeret evaluation på test set og logger alt til wandb
def final_evaluation(model, test_loader, class_names, best_valid_acc, best_epoch, training_time):
    
    model.eval()
    
    #tracking variables
    all_predictions = []
    all_labels = []
    all_probs = []
    
    class_correct = {name: 0 for name in class_names}
    class_total = {name: 0 for name in class_names}
    confusion_pairs = {}
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            #gem alle predictions
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probabilities.cpu().numpy())
            
            #beregn per-class metrics
            for i in range(len(labels)):
                true_label = labels[i].item()
                pred_label = predicted[i].item()
                true_class = class_names[true_label]
                pred_class = class_names[pred_label]
                
                class_total[true_class] += 1
                if true_label == pred_label:
                    class_correct[true_class] += 1
                else:
                    pair = f"{true_class} -> {pred_class}"
                    confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
    
    #beregn metrics
    total_correct = sum(class_correct.values())
    total_samples = sum(class_total.values())
    overall_accuracy = 100. * total_correct / total_samples if total_samples > 0 else 0
    
    #log til wandb
    if USE_WANDB:
        #overall metrics
        wandb.log({
            'final/overall_accuracy': overall_accuracy,
            'final/best_valid_accuracy': best_valid_acc,
            'final/best_epoch': best_epoch,
            'final/training_time_minutes': training_time/60,
            'final/total_samples': total_samples
        })
        
        #per-class accuracy
        for class_name in class_names:
            acc = (class_correct[class_name] / class_total[class_name] * 100) if class_total[class_name] > 0 else 0
            wandb.log({
                f'final/class_accuracy/{class_name}': acc,
                f'final/class_total/{class_name}': class_total[class_name],
                f'final/class_correct/{class_name}': class_correct[class_name]
            })
        
        #confusion matrix
        if SAVE_CONFUSION_MATRIX:
            wandb.log({
                "final/confusion_matrix": wandb.plot.confusion_matrix(
                    probs=None,
                    y_true=all_labels,
                    preds=all_predictions,
                    class_names=class_names,
                    title="Final Confusion Matrix (Test Set)"
                )
            })
        
        #log top confusion pairs
        if confusion_pairs:
            sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:5]
            confusion_table = wandb.Table(columns=["Confusion Pair", "Count"])
            for pair, count in sorted_pairs:
                confusion_table.add_data(pair, count)
            wandb.log({"final/top_confusions": confusion_table})
        
        #worst performing class
        worst_class = min(class_names, key=lambda c: (class_correct[c] / class_total[c]) if class_total[c] > 0 else 1)
        worst_acc = (class_correct[worst_class] / class_total[worst_class] * 100) if class_total[worst_class] > 0 else 0
        wandb.log({
            'final/worst_class': worst_class,
            'final/worst_class_accuracy': worst_acc
        })
        
        print(f"   Final accuracy: {overall_accuracy:.2f}%")
        print(f"   Per-class:")
        for class_name in class_names:
            acc = (class_correct[class_name] / class_total[class_name] * 100) if class_total[class_name] > 0 else 0
            print(f"      {class_name}: {acc:.2f}%")
        print(f"   Worst performing: {worst_class} ({worst_acc:.2f}%)")
        if confusion_pairs:
            print(f"   Top confusion: {sorted_pairs[0][0]} ({sorted_pairs[0][1]} times)")

#main funktion der kører hele træningen
def main():
    
    print("Starting training of computer vision neural network ZtoH classifier")
    print(f"Device: {DEVICE}")
    
    #checker om CUDA er tilgængelig, stopper hvis ikke
    if not torch.cuda.is_available():
        print("\nFEJL: CUDA ikke tilgængelig")
        print("Træning kræver GPU for at køre")
        print("\nInstaller CUDA toolkit og PyTorch med CUDA support:")
        print("https://pytorch.org/get-started/locally/")
        return
    
    #sætter seed for reproducerbarhed
    seed_everything(RANDOM_SEED)
    
    #laver resultat mappen hvis den ikke findes
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    #loader data
    train_loader, valid_loader, class_names, test_loader = get_data_loaders()
    
    #initialize wandb hvis enabled
    if USE_WANDB:
        wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            config={
                'model_type': MODEL_TYPE,
                'optimizer': OPTIMIZER,
                'batch_size': BATCH_SIZE,
                'epochs': NUM_EPOCHS,
                'learning_rate': LEARNING_RATE,
                'weight_decay': WEIGHT_DECAY,
                'use_warmup': USE_WARMUP,
                'warmup_epochs': WARMUP_EPOCHS,
                'warmup_start_lr': WARMUP_START_LR,
                'lr_scheduler': LR_SCHEDULER,
                'lr_patience': LR_PATRIENCE,
                'lr_factor': LR_FACTOR,
                'image_size': IMAGE_SIZE,
                'random_horizontal_flip': RANDOM_HORIZONTAL_FLIP,
                'random_rotation': RANDOM_ROTATION,
                'color_jitter_brightness': COLOR_JITTER_BRIGHTNESS,
                'color_jitter_contrast': COLOR_JITTER_CONTRAST,
                'color_jitter_saturation': COLOR_JITTER_SATURATION,
                'random_seed': RANDOM_SEED,
                'num_classes': len(class_names),
                'class_names': class_names
            }
        )
        print(f"   Wandb tracking enabled: {wandb.run.url}")
    
    #laver model og flytter til GPU hvis muligt
    print(f"\nBygger model...")
    model = BigCatStripesCNN(num_classes=len(class_names))
    model = model.to(DEVICE)
    
    #printer hvor mange parametre modellen har
    num_params = model.count_parameters()
    print(f"   Parametre: {num_params:,}")
    
    #log model til wandb
    if USE_WANDB:
        wandb.watch(model, log='all', log_freq=100)
    
    #CrossEntropyLoss er standard for klassificering, den combinerer softmax og negative log likelihood
    criterion = nn.CrossEntropyLoss()
    
    #optimizer valg - AdamW er en forbedret version af Adam der decoupler weight decay fra gradient updates, giver bedre generalisering
    if OPTIMIZER.lower() == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        print(f"   Optimizer: AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    else:
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        print(f"   Optimizer: Adam (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    
    #ReduceLROnPlateau reducer learning rate når validation loss ikke bliver bedre, hjælper med at finde optimum
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=LR_FACTOR, patience=LR_PATRIENCE, verbose=True
    )
    
    #tracking variables for at gemme den bedste model
    best_valid_acc = 0.0
    best_epoch = 0
    
    print(f"\nTræner i {NUM_EPOCHS} epochs...")
    if USE_WARMUP:
        print(f"   Warmup: {WARMUP_EPOCHS} epochs ({WARMUP_START_LR:.2e} -> {LEARNING_RATE:.2e})")
    print("=" * 70)
    
    start_time = time.time()
    
    #main trænings loop
    for epoch in range(NUM_EPOCHS):
        
        #apply warmup LR hvis enabled
        if USE_WARMUP and epoch < WARMUP_EPOCHS:
            current_lr = warmup_lr(epoch, WARMUP_EPOCHS, WARMUP_START_LR, LEARNING_RATE)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
        
        #træner en epoch
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, epoch)
        
        #validerer
        valid_loss, valid_acc = validate(model, valid_loader, criterion, DEVICE)
        
        #opdaterer learning rate baseret på validation loss (kun efter warmup)
        if not USE_WARMUP or epoch >= WARMUP_EPOCHS:
            scheduler.step(valid_loss)
        
        #printer resultat
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}:")
        print(f"  Train -> Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  Valid -> Loss: {valid_loss:.4f}, Acc: {valid_acc:.2f}%")
        print(f"  Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        #log til wandb
        if USE_WANDB:
            wandb.log({
                'epoch': epoch + 1,
                'train/loss': train_loss,
                'train/accuracy': train_acc,
                'valid/loss': valid_loss,
                'valid/accuracy': valid_acc,
                'learning_rate': optimizer.param_groups[0]['lr']
            })
        
        #gemmer modellen hvis det er den bedste indtil videre
        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            best_epoch = epoch + 1
            
            model_path = os.path.join(SAVE_DIR, MODEL_SAVE_NAME)
            
            #gemmer model state, optimizer state og lidt metadata
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'train_acc': train_acc,
                'valid_loss': valid_loss,
                'valid_acc': valid_acc,
                'class_names': class_names
            }, model_path)
            
            print(f"  Bedste model gemt (acc: {valid_acc:.2f}%)")
        
        print("-" * 70)
    
    #træning færdig
    elapsed_time = time.time() - start_time
    print(f"\nTræning færdig")
    print(f"Tid: {elapsed_time/60:.2f} minutter")
    print(f"Bedste validation accuracy: {best_valid_acc:.2f}% (epoch {best_epoch})")
    print(f"Model gemt til: {os.path.join(SAVE_DIR, MODEL_SAVE_NAME)}")
    
    #kør final evaluation på test set og log til wandb
    if USE_WANDB and EVALUATE_DURING_TRAINING:
        if test_loader:
            print("\nKører final evaluation på test set...")
            final_evaluation(model, test_loader, class_names, best_valid_acc, best_epoch, elapsed_time)
        else:
            print("\n[WARN] Test set ikke fundet - bruger validation set til final evaluation")
            final_evaluation(model, valid_loader, class_names, best_valid_acc, best_epoch, elapsed_time)
    
    #log final metrics og gem model til wandb
    if USE_WANDB:
        #gem model artifact til wandb
        artifact = wandb.Artifact('model', type='model')
        artifact.add_file(os.path.join(SAVE_DIR, MODEL_SAVE_NAME))
        wandb.log_artifact(artifact)
        wandb_url = wandb.run.url  #gem URL før finish
        wandb.finish()
        print(f"Model og evaluation uploaded til wandb: {wandb_url}")

if __name__ == '__main__':
    main()
