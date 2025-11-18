#denne fil checker om alt er sat op korrekt før man træner modellen

import sys
import os

def check_python_version():
    """Checker om python version er okay"""
    print("Checker Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"   OK - Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"   FEJL - Python {version.major}.{version.minor}.{version.micro} (minimum 3.8 required)")
        return False

def check_packages():
    """Checker om alle pakker er installeret"""
    print("\nChecker pakker...")
    
    required_packages = [
        'torch',
        'torchvision',
        'numpy',
        'PIL',
        'matplotlib',
        'seaborn',
        'sklearn',
        'tqdm',
        'gradio'
    ]
    
    missing = []
    
    for package in required_packages:
        try:
            if package == 'PIL':
                __import__('PIL')
            elif package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            print(f"   OK - {package}")
        except ImportError:
            print(f"   FEJL - {package} mangler")
            missing.append(package)
    
    if missing:
        print(f"\nInstall manglende pakker med:")
        print(f"   pip install {' '.join(missing)}")
        return False
    
    return True

def check_cuda():
    """Checker om CUDA/GPU er tilgængelig"""
    print("\nChecker GPU support...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   OK - CUDA tilgængelig")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            return True
        else:
            print(f"   INFO - CUDA ikke tilgængelig, bruger CPU")
            print(f"   (Det virker stadig, bare langsommere)")
            return True
    except:
        print(f"   FEJL - Kan ikke checke CUDA")
        return False

def check_dataset():
    """Checker om datasættet er på plads"""
    print("\nChecker datasæt...")
    
    import config
    TRAIN_DIR = config.TRAIN_DIR
    VALID_DIR = config.VALID_DIR
    
    if not os.path.exists(TRAIN_DIR):
        print(f"   FEJL - Træningsdata mangler: {TRAIN_DIR}")
        return False
    
    if not os.path.exists(VALID_DIR):
        print(f"   FEJL - Valideringsdata mangler: {VALID_DIR}")
        return False
    
    #tæller billeder
    train_classes = os.listdir(TRAIN_DIR)
    valid_classes = os.listdir(VALID_DIR)
    
    print(f"   OK - Træningsdata fundet: {TRAIN_DIR}")
    total_train = 0
    for class_name in train_classes:
        class_path = os.path.join(TRAIN_DIR, class_name)
        if os.path.isdir(class_path):
            num_images = len([f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png', '.JPG'))])
            print(f"      - {class_name}: {num_images} billeder")
            total_train += num_images
    
    print(f"   OK - Valideringsdata fundet: {VALID_DIR}")
    total_valid = 0
    for class_name in valid_classes:
        class_path = os.path.join(VALID_DIR, class_name)
        if os.path.isdir(class_path):
            num_images = len([f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png', '.JPG'))])
            print(f"      - {class_name}: {num_images} billeder")
            total_valid += num_images
    
    print(f"\n   Total: {total_train} træning, {total_valid} validering")
    
    if total_train == 0:
        print(f"   FEJL - Ingen træningsbilleder fundet")
        return False
    
    if total_valid == 0:
        print(f"   ADVARSEL - Ingen valideringsbilleder fundet")
    
    return True

def check_config():
    """Checker om config er okay"""
    print("\nChecker configuration...")
    try:
        import config
        print(f"   OK - Config loaded")
        print(f"   Batch size: {config.BATCH_SIZE}")
        print(f"   Epochs: {config.NUM_EPOCHS}")
        print(f"   Learning rate: {config.LEARNING_RATE}")
        print(f"   Image size: {config.IMAGE_SIZE}")
        return True
    except Exception as e:
        print(f"   FEJL - Config fejl: {e}")
        return False

def check_model():
    """Checker om model kan loades"""
    print("\nChecker model...")
    try:
        from model import BigCatStripesCNN
        model = BigCatStripesCNN(num_classes=4)
        num_params = model.count_parameters()
        print(f"   OK - Model kan bygges")
        print(f"   Parametre: {num_params:,}")
        return True
    except Exception as e:
        print(f"   FEJL - Model fejl: {e}")
        return False

def main():
    print("=" * 70)
    print("SETUP VERIFICATION - Computer Vision Neural Network ZtoH Classifier")
    print("=" * 70)
    
    checks = []
    
    checks.append(("Python version", check_python_version()))
    checks.append(("Pakker", check_packages()))
    checks.append(("GPU support", check_cuda()))
    checks.append(("Datasæt", check_dataset()))
    checks.append(("Configuration", check_config()))
    checks.append(("Model", check_model()))
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    all_passed = True
    for check_name, passed in checks:
        status = "OK" if passed else "FEJL"
        print(f"{status} - {check_name}")
        if not passed:
            all_passed = False
    
    print("=" * 70)
    
    if all_passed:
        print("\nAlt ser godt ud - Klar til at træne modellen")
        print("\nNæste step: python train.py")
    else:
        print("\nNogle checks failed - Fix problemerne før træning")
    
    print()

if __name__ == '__main__':
    main()
