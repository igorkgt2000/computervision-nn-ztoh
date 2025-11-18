# 🚀 Simplified Workflow med Wandb

## Nyt Simple Workflow

Før skulle du køre `train.py` OG `evaluate.py` separat. Nu logger **alt automatisk til wandb** under træning!

### ✅ Ny Måde (Super Simple)

```bash
# 1. Træn model - alt logges automatisk til wandb
python train.py
```

**Det er det!** 🎉

Når træningen er færdig får du:
- ✅ Live training curves (loss/accuracy)
- ✅ Final evaluation metrics
- ✅ Confusion matrix
- ✅ Per-class accuracy
- ✅ Top confusion pairs
- ✅ Worst performing class
- ✅ Model uploaded til cloud
- ✅ Wandb dashboard link

### 🔗 Hvad Sker Der?

```
python train.py
│
├─ Initialiserer wandb
│   └─ Logger alle config settings
│
├─ Træner model (30 epochs)
│   └─ Logger train/valid loss & accuracy hver epoch
│
├─ Kører automatisk evaluation
│   ├─ Beregner per-class metrics
│   ├─ Genererer confusion matrix
│   ├─ Finder top confusions
│   └─ Logger ALT til wandb
│
└─ Uploader model til wandb
    └─ Printer wandb dashboard link
```

## 📊 Sammenlign Experiments

### Workflow for at teste forskellige configs:

```bash
# Experiment 1: Baseline
python train.py
# → Gå til wandb link og bookmark

# Experiment 2: Øg weight decay
# Rediger config.py: WEIGHT_DECAY = 0.001
python train.py
# → Nyt wandb run

# Experiment 3: Reducer rotation
# Rediger config.py: RANDOM_ROTATION = 10
python train.py
# → Nyt wandb run

# Sammenlign alle 3 på wandb.ai:
# - Select alle 3 runs i tabellen
# - Klik "Compare"
# - Se hvilken config der performer bedst!
```

## 🎯 Hvad Logges Til Wandb?

### Under Training (hver epoch):
- `train/loss` - Training loss
- `train/accuracy` - Training accuracy  
- `valid/loss` - Validation loss
- `valid/accuracy` - Validation accuracy
- `learning_rate` - Current learning rate

### Final Evaluation (efter træning):
- `final/overall_accuracy` - Total accuracy
- `final/best_valid_accuracy` - Bedste accuracy under træning
- `final/best_epoch` - Hvilket epoch var bedst
- `final/training_time_minutes` - Total træningstid
- `final/class_accuracy/{class}` - Accuracy for hver klasse
- `final/confusion_matrix` - Interaktiv confusion matrix
- `final/top_confusions` - Tabel med top 5 confusions
- `final/worst_class` - Klasse med lavest accuracy
- `final/worst_class_accuracy` - Den klasses accuracy

### Config Settings:
- Alle hyperparameters fra config.py
- Model architecture
- Data augmentation settings

### Artifacts:
- Trained model (.pth fil)

## 🔧 Optional: Vil du stadig have lokale .md rapporter?

Du kan stadig køre evaluate.py hvis du vil have lokale conf.vX.md filer:

```bash
python train.py        # Træn + log til wandb
python evaluate.py     # Generer conf.v1.md (og log også til wandb)
```

Men det er **ikke nødvendigt** - wandb har allerede alle metrics!

## 💡 Wandb Features Du Skal Bruge

### 1. Live Training View
- Åbn wandb linket mens modellen træner
- Se loss/accuracy curves i real-time
- Se hvor lang tid der er tilbage

### 2. Run Comparison
- Vælg 2+ runs i workspace
- Klik "Compare"
- Se side-by-side comparison af:
  - Training curves
  - Final metrics
  - Config differences

### 3. Confusion Matrix
- Klik på en run
- Find "final/confusion_matrix" under Media
- Interaktiv - hover for at se tal
- Se præcis hvor modellen fejler

### 4. Charts Panel
- "Parallel Coordinates" plot
  - Find hvilke hyperparameters korrelerer med god accuracy
- Scatter plots
  - Plot accuracy vs learning rate
  - Find optimal hyperparameter ranges

### 5. Table View
- Se alle runs i en tabel
- Sort by accuracy
- Filter by config values
- Find din bedste model hurtigt

## 🎨 Eksempel Output

```
Starting training of computer vision neural network ZtoH classifier
Device: cuda
   Wandb tracking enabled: https://wandb.ai/username/computervision-nn-ztoh/runs/abc123

Bygger model...
   Parametre: 11,181,316

Træner i 30 epochs...
======================================================================
Epoch 1/30:
  Train -> Loss: 1.2345, Acc: 45.67%
  Valid -> Loss: 1.1234, Acc: 52.63%
  Learning rate: 0.001000
----------------------------------------------------------------------
...
======================================================================

Træning færdig
Tid: 11.49 minutter
Bedste validation accuracy: 84.21% (epoch 12)
Model gemt til: resultat\supersej_model.pth

Kører final evaluation...
   Final accuracy: 84.21%
   Per-class:
      hest: 100.00%
      lion: 100.00%
      tiger: 100.00%
      zebra: 40.00%
   Worst performing: zebra (40.00%)
   Top confusion: zebra -> hest (3 times)
Model and evaluation uploaded to wandb: https://wandb.ai/username/computervision-nn-ztoh/runs/abc123
```

## ⚙️ Settings

I `config.py`:

```python
USE_WANDB = True  # Enable/disable wandb
EVALUATE_DURING_TRAINING = True  # Kør evaluation automatisk
SAVE_CONFUSION_MATRIX = True  # Gem confusion matrix til wandb
```

## 🚫 Disable Wandb

Hvis du ikke vil bruge wandb:

```python
# I config.py
USE_WANDB = False
```

Så virker alt som før, bare uden wandb logging.

## 🎯 Next Steps

1. ✅ Træn en model: `python train.py`
2. 📊 Åbn wandb dashboard (klik på linket)
3. 🔧 Juster config baseret på results
4. 🔁 Træn igen og sammenlign
5. 🏆 Find optimal config!

---

**Pro Tip:** Bookmark dit wandb project link så du nemt kan tilgå det:
`https://wandb.ai/your-username/computervision-nn-ztoh`

