# Configuration file with all settings and hyperparameters for model training

import torch 

#data directories
DATA_DIR = 'datasets'
TRAIN_DIR = 'datasets/træning'
VALID_DIR = 'datasets/validering'
TEST_DIR = 'datasets/test'  #test set for final evaluation

#modellens arkitektur 
MODEL_TYPE = 'resnet'

# Batch size determines how many images are processed at once during training
# Larger batches provide more stable gradient updates and more accurate accuracy measurements
BATCH_SIZE = 128  # Increased from 64 to 128 for more stable gradients

# Number of training epochs - more epochs can improve the model up to a certain point
# This is something you typically need to experiment with to find the right balance
NUM_EPOCHS = 30  # Set back to 30 for testing with pretrained weights

# Learning rate controls how much the weights update during optimization
# Lower values mean slower but more stable learning, while higher rates can cause overcorrection
LEARNING_RATE = 0.001

# Weight decay helps prevent overfitting by reducing larger weights
# This keeps the network balanced and prevents it from overtraining on the data 
WEIGHT_DECAY = 0.0001

# Optimizer type - AdamW is an improved version of Adam that handles weight decay better
OPTIMIZER = 'adamw'  # Choose between 'adam' or 'adamw'

# Warmup settings - gradually increase learning rate at the start of training
# This prevents overly aggressive updates early on when weights are random
USE_WARMUP = False  # Disabled warmup for pretrained weights test
WARMUP_EPOCHS = 5  # Number of epochs to gradually increase LR from WARMUP_START_LR to LEARNING_RATE
WARMUP_START_LR = 1e-6  # Start with very low LR and gradually increase

# Learning rate scheduler settings - controls how much the LR is reduced
# These settings help find optimal results by adjusting the learning rate when progress stalls
LR_SCHEDULER = 'plateau'
LR_PATRIENCE = 3  # Wait 3 epochs before reducing LR (more aggressive than previous 5)
LR_FACTOR = 0.25  # Reduce LR to 25% when plateau is detected (very aggressive)

# Image size for resizing - smaller images are easier to compute, larger images have more detail
IMAGE_SIZE = 224

# Mean and standard deviation values for RGB normalization
# These keep the values in a good range for the network (ImageNet standard values)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Data augmentation settings - these transformations are applied randomly during training
# Instead of generating augmented data beforehand, we apply these transformations on-the-fly
RANDOM_HORIZONTAL_FLIP = 0.5
RANDOM_ROTATION = 15
# Color jitter is reduced because color is very important for distinguishing tigers (orange stripes) 
# from zebras (white stripes) - we don't want to destroy this information
COLOR_JITTER_BRIGHTNESS = 0.1  # Reduced from 0.2 to preserve colors better
COLOR_JITTER_CONTRAST = 0.15   # Some contrast variation is okay
COLOR_JITTER_SATURATION = 0.05 # Very reduced so orange on tigers doesn't become gray like zebras

# Output settings - where to save files and what to name the model
SAVE_DIR = 'resultat'
MODEL_SAVE_NAME = 'supersej_model.pth'

# GPU acceleration - explicit cuda:0 to use NVIDIA RTX 4050 (not AMD integrated graphics)
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# Reproducibility - using the same seed with these settings and same data will produce reproducible results
RANDOM_SEED = 42

# How often to print progress updates during training (acts as a progress indicator)
PRINT_FREQUENCY = 10

#wandb tracking - primary experiment tracking tool
USE_WANDB = True
WANDB_API_KEY = ''  # Set your API key here - keep it private, don't commit to GitHub
WANDB_PROJECT = 'computervision-nn-ztoh'
WANDB_ENTITY = None  #sæt til dit wandb username hvis du vil, ellers None

# Evaluation settings
EVALUATE_DURING_TRAINING = True  # Run automatic evaluation at the end of training and log to wandb
SAVE_CONFUSION_MATRIX = True  # Save confusion matrix to wandb
