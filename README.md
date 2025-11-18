# Computer Vision Neural Network ZtoH - Image Classifier

A deep learning project that classifies images of **lions, tigers, horses, and zebras**.

## Om Projektet

Dette projekt bruger **Convolutional Neural Networks (CNN)** med transfer learning til at klassificere fire forskellige dyrearter. Modellen er baseret på ResNet18 pre-trænet på ImageNet og finetunet på vores datasæt.

### Datasæt
- **Zebra og heste datasæt:** https://www.kaggle.com/datasets/balraj98/horse2zebra-dataset/data
- **Løve tiger datasæt:** https://www.kaggle.com/datasets/patriciabrezeanu/big-cats-image-classification-dataset

**Træning:**
- ca. 110 heste
- ca. 173 løver  
- ca. 184 tigre
- ca. 134 zebraer
- **Total: ca. 601 billeder**

**Validering:**
- 4-5 billeder per klasse
- **Total: ca. 19 billeder**

## Kom I Gang

### 1. Installer dependencies
```bash
pip install -r requirements.txt
```

### 2. Verificer setup
```bash
python check_setup.py
```

### 3. Træn modellen
```bash
python train.py
```

### 4. Test modellen
```bash
python test.py
```

### 5. Start Web UI
```bash
python app.py
```
Eller dobbeltklik på `launch_ui.bat` (Windows)

## Projekt Struktur

```
├── config.py              # Alle hyperparametre og indstillinger
├── model.py               # Neural network architecture (BigCatStripesCNN)
├── train.py               # Træning script med data augmentation
├── predict.py             # Prediction utilities
├── test.py                # Evaluering med metrics og visualiseringer
├── app.py                 # Web UI (Gradio)
├── check_setup.py         # Setup verification
├── check_gpu.py           # GPU check
├── launch_ui.bat          # UI launcher (Windows)
├── datasets/              # Datasæt mapper
│   ├── træning/           # Træningsdata
│   └── validering/        # Valideringsdata
└── resultat/              # Gemte modeller og grafer
```

## Features

- Transfer Learning med ResNet18
- Data Augmentation (flips, rotations, color jitter)
- GPU Support (automatisk fallback til CPU)
- Web UI til drag-and-drop predictions
- Comprehensive Metrics (confusion matrix, ROC curves, accuracy)
- Reproducerbare resultater (seed control)

## Teknologier

- **PyTorch** - Deep learning framework
- **torchvision** - Computer vision library
- **Gradio** - Web UI
- **ResNet18** - Pre-trained neural network
- **matplotlib/seaborn** - Visualiseringer

## System Requirements

- Python 3.8+
- CUDA-capable GPU (valgfrit, men anbefalet)
- ca. 2GB disk space for dependencies
- ca. 500MB for datasæt

## Performance

Modellen kan typisk opnå:
- **Training accuracy:** 85-95%
- **Validation accuracy:** 80-90%
- **Training tid:** 10-20 minutter (med GPU)

## Web UI

Web interfacet lader dig:
- Upload billeder via drag-and-drop
- Få øjeblikkelige predictions
- Se probability fordeling for alle klasser
- Se confidence score

## Licens

Dette er et uddannelsesprojekt lavet til kursus i Deep Learning (Efterår 2025).

---

**Lavet med PyTorch**


hest: 1360 train (79.3%), 216 val (12.6%), 140 test (8.2%) | total=1716
lion: 2354 train (78.4%), 396 val (13.2%), 254 test (8.5%) | total=3004
tiger: 2098 train (78.8%), 344 val (12.9%), 222 test (8.3%) | total=2664
zebra: 2642 train (78.7%), 424 val (12.6%), 292 test (8.7%) | total=3358