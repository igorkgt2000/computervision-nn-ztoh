# 📊 Weights & Biases Integration Guide

## Hvad er Weights & Biases?

Weights & Biases (wandb) er et MLOps platform der automatisk tracker dine machine learning experiments. I stedet for at kigge på terminal output og lokale .md filer, får du:

- **Live training curves** - se loss og accuracy i realtid
- **Experiment comparison** - sammenlign forskellige config runs side-by-side
- **Beautiful visualizations** - confusion matrices, ROC curves, histograms
- **Cloud storage** - tilgå dine experiments fra enhver computer
- **Team collaboration** - del results med andre

## 🚀 Quick Start

### 1. Installer wandb

```bash
pip install wandb
```

Eller hvis du allerede har kørt:
```bash
pip install -r requirements.txt
```

### 2. Check Config

Åbn `config.py` og tjek at wandb settings er korrekte:

```python
USE_WANDB = True  # Sæt til False for at disable
WANDB_API_KEY = 'din_api_key'  # Allerede sat op
WANDB_PROJECT = 'computervision-nn-ztoh'  # Project name on wandb
WANDB_ENTITY = None  # Dit wandb username (valgfrit)
```

### 3. Træn Model

```bash
python train.py
```

Du vil se output som:
```
Wandb tracking enabled: https://wandb.ai/your-username/computervision-nn-ztoh/runs/xxxxx
```

Klik på linket for at se live training!

### 4. Evaluer Model

```bash
python evaluate.py
```

Dette uploader:
- Confusion matrix
- Per-class accuracy
- Overall metrics
- Din conf.vX.md rapport

## 📈 Hvad Trackes?

### Under Training (`train.py`)

- **Metrics per epoch:**
  - `train/loss` - Training loss
  - `train/accuracy` - Training accuracy
  - `valid/loss` - Validation loss
  - `valid/accuracy` - Validation accuracy
  - `learning_rate` - Current learning rate

- **Config parameters:**
  - Alle hyperparameters fra `config.py`
  - Batch size, epochs, learning rate, etc.
  - Data augmentation settings

- **Final:**
  - `best_valid_accuracy` - Bedste validation accuracy
  - `best_epoch` - Hvilket epoch var bedst
  - `total_training_time_minutes` - Total træningstid
  - Model artifact (selve .pth filen)

### Under Evaluation (`evaluate.py`)

- **Overall metrics:**
  - `eval/overall_accuracy`
  - `eval/total_predictions`
  - `eval/correct` / `eval/incorrect`

- **Per-class metrics:**
  - `eval/class_accuracy/{class_name}` - Accuracy for hver klasse
  - `eval/class_total/{class_name}` - Antal samples per klasse
  - `eval/class_correct/{class_name}` - Korrekte predictions per klasse

- **Visualizations:**
  - Confusion matrix (interaktiv)
  - conf.vX.md rapport (uploaded)

## 🎯 Workflow Eksempel

```bash
# Experiment 1: Baseline
python train.py  # → wandb link
python evaluate.py  # → conf.v1.md + wandb logging

# Experiment 2: Øg weight decay
# Rediger config.py: WEIGHT_DECAY = 0.001
python train.py  # → nyt wandb run
python evaluate.py  # → conf.v2.md + wandb logging

# Experiment 3: Reducer rotation augmentation
# Rediger config.py: RANDOM_ROTATION = 10
python train.py  # → nyt wandb run
python evaluate.py  # → conf.v3.md + wandb logging
```

## 📊 Sådan Bruger Du Wandb Dashboard

### 1. Workspace Overview

- Go to: `https://wandb.ai/your-username/computervision-nn-ztoh`
- Se alle dine runs i en tabel
- Sort by accuracy for at finde bedste model

### 2. Sammenlign Runs

- Select 2+ runs i tabellen
- Klik "Compare"
- Se side-by-side:
  - Training curves
  - Config differences
  - Final metrics

### 3. Charts Panel

- Se accuracy over tid for alle runs
- Parallel coordinates plot (find patterns)
- Scatter plot (accuracy vs learning rate)

### 4. Confusion Matrix

- Klik på en evaluation run
- Se confusion matrix under "Media"
- Interaktiv - hover for detaljer

## 🔧 Troubleshooting

### "wandb not logged in"

```bash
wandb login
# Paste din API key når prompted
```

### Disable Wandb Midlertidigt

I `config.py`:
```python
USE_WANDB = False
```

### Wandb Er Langsomt

Wandb kører i baggrunden og påvirker ikke træning speed. Men hvis du vil:
```python
USE_WANDB = False  # I config.py
```

### Se Gamle Runs

Alle runs gemmes permanent på wandb.ai - du kan altid gå tilbage og se dem!

## 💡 Pro Tips

1. **Giv runs beskrivende names:**
   - I train.py kan du ændre run name:
   ```python
   wandb.init(
       project=WANDB_PROJECT,
       name="experiment-high-weight-decay",  # Custom name
       ...
   )
   ```

2. **Tag dine experiments:**
   ```python
   wandb.init(
       ...,
       tags=["baseline", "zebra-fix", "production"]
   )
   ```

3. **Notes til dig selv:**
   ```python
   wandb.init(
       ...,
       notes="Testing reduced color jitter to improve tiger/zebra distinction"
   )
   ```

4. **Sammenlign config settings:**
   - Brug "Parallel Coordinates" plot i wandb
   - Find hvilke hyperparameters der korrelerer med høj accuracy

5. **Download models fra wandb:**
   - Alle modeller gemmes som artifacts
   - Download fra browser hvis du mister lokal fil

## 🎨 Eksempel Screenshots

(Gå til wandb.ai for at se)

- Training curves: Loss/accuracy over epochs
- Confusion matrix: Visual af model mistakes
- Run comparison: Side-by-side af 5+ experiments
- Hyperparameter importance: Hvilke settings betyder mest?

## 📚 Mere Info

- Wandb Docs: https://docs.wandb.ai
- Quickstart: https://docs.wandb.ai/quickstart
- PyTorch Guide: https://docs.wandb.ai/guides/integrations/pytorch

---

**VIGTIGT:** Hold din `WANDB_API_KEY` privat! Del den ikke på GitHub eller offentligt.

