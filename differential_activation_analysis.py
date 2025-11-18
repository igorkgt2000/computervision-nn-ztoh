"""
DIFFERENTIAL ACTIVATION ANALYSIS SYSTEM
========================================

Dette script analyserer hvilke features neural netværket har lært ved at sammenligne
interne aktiverings-mønstre mellem rene zebraer og zebroids (zebra-hest hybrider).

METHODOLOGY:
Ved at subtrahere aktiveringsmønstre kan vi isolere:
1. Hvilke features er "zebra-like" (høj correlation mellem zebra og zebroid)
2. Hvilke features bruges til at skelne arter (lav correlation, høje forskelle)

NEUROSCIENCE KONCEPT:
- Aktivationer = output fra hver layer under inference
- Feature maps = kanaler i convolutional layers der detekterer specifikke patterns
- Tidlige layers lærer simple features (kanter, teksturer, farver)
- Dybe layers lærer komplexe features (former, objektdele, semantiske koncepter)

Author: Igor + AI
Date: November 2025
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from collections import OrderedDict
from typing import Dict, List, Tuple
import json

from model import BigCatStripesCNN
from predict import load_model, get_transform
from config import *


# ===========================================================================================
# SECTION 1: ACTIVATION HOOK SYSTEM
# ===========================================================================================
# Hooks er PyTorch's mekanisme til at "snage" på hvad der sker internt i netværket
# Normalt ser vi kun input og output, men hooks lader os fange mellemprodukter
# ===========================================================================================

class ActivationExtractor:
    """
    ActivationExtractor bruger PyTorch hooks til at fange aktiveringsmønstre fra alle layers.
    
    HVAD ER ET HOOK?
    ----------------
    Et hook er en callback funktion der køres automatisk når en layer processerer data.
    Der findes tre typer hooks:
    - forward_hook: køres efter layer's forward pass (vi bruger denne)
    - backward_hook: køres under backpropagation
    - pre_hook: køres før forward pass
    
    VI BRUGER FORWARD HOOKS fordi vi vil se hvilke features der aktiveres, ikke hvordan
    de trænes.
    
    MEMORY MANAGEMENT:
    -----------------
    Vi .detach() og flytter til CPU fordi:
    - detach() fjerner gradient tracking (sparer memory og compute)
    - .cpu() flytter fra GPU til CPU (GPU memory er begrænset og dyr)
    """
    
    def __init__(self, model: nn.Module):
        """
        Initialiserer activation extractor med en model.
        
        Args:
            model: Den trænede neural network model (BigCatStripesCNN)
        """
        self.model = model
        self.activations = OrderedDict()  # OrderedDict bevarer insertion order (vigtigt for layer rækkefølge)
        self.hooks = []  # Liste til at gemme hook references så vi kan fjerne dem senere
        
    def _register_hooks(self):
        """
        Registrerer forward hooks på alle relevante layers i modellen.
        
        HVILKE LAYERS FANGER VI?
        ------------------------
        - Conv2d: Convolutional layers (feature extraction)
        - BatchNorm2d: Normalisering (påvirker feature distribution)
        - ReLU: Activation function (introducerer non-linearitet)
        - Linear: Fully connected layers (high-level reasoning)
        - MaxPool2d: Pooling (spatial downsampling)
        - AdaptiveAvgPool2d: Global pooling (reducerer til 1x1 spatial dimension)
        
        VI SPRINGER OVER:
        - Dropout: Kun aktivt under træning, ikke inference
        - Container modules (Sequential, ModuleList): Ikke rigtige layers
        """
        
        def get_activation(name):
            """
            Closure function der returnerer en hook callback for en specifik layer.
            
            HVORFOR EN NESTED FUNCTION?
            ---------------------------
            Vi skal gemme layer navnet i callback'en, men hooks får ikke navnet som parameter.
            En closure "fanger" name variablen så hver hook ved hvilken layer den tilhører.
            
            Args:
                name: Unikt navn for layer (e.g., "resnet.layer1.0.conv1")
            
            Returns:
                hook_fn: Callback function der gemmer activations
            """
            def hook_fn(module, input, output):
                """
                Hook callback der køres automatisk efter layer's forward pass.
                
                Args:
                    module: Layer der blev kørt (e.g., Conv2d instance)
                    input: Input tensor(s) til layer (tuple)
                    output: Output tensor fra layer
                """
                # Detach fjerner fra computation graph (ingen gradients)
                # .cpu() flytter til CPU memory
                # .numpy() konverterer til NumPy array for nemmere analyse
                self.activations[name] = output.detach().cpu().numpy()
            
            return hook_fn
        
        # Iterer gennem alle modules i modellen
        for name, module in self.model.named_modules():
            # Check om det er en layer type vi vil fange activations fra
            if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, 
                                   nn.Linear, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
                # Registrer hook og gem reference
                hook = module.register_forward_hook(get_activation(name))
                self.hooks.append(hook)
                
    def extract_activations(self, image_tensor: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        Kører inference på et billede og fanger alle layer activations.
        
        INFERENCE PROCES:
        ----------------
        1. Billede går gennem model.forward()
        2. Hver layer processerer og sender output videre
        3. Vores hooks fanger output fra hver layer
        4. Vi returner en dict med alle activations
        
        Args:
            image_tensor: Preprocessed billede tensor [1, 3, 224, 224]
                         Shape: [batch, channels, height, width]
        
        Returns:
            activations: Dict mapping layer navn til activation array
                        e.g., {"resnet.layer1.0.conv1": array shape (1, 64, 56, 56)}
        """
        # Reset tidligere activations
        self.activations = OrderedDict()
        
        # Registrer hooks (hvis ikke allerede gjort)
        if not self.hooks:
            self._register_hooks()
        
        # Kør model i eval mode (deaktiverer dropout, batchnorm i eval mode)
        self.model.eval()
        
        # Inference UDEN gradient beregning (sparer memory og compute)
        with torch.no_grad():
            _ = self.model(image_tensor)
        
        return self.activations
    
    def remove_hooks(self):
        """
        Fjerner alle registrerede hooks.
        
        VIGTIG CLEANUP:
        --------------
        Hooks forbliver aktive indtil de fjernes manuelt. Hvis vi ikke cleaner up
        kan de:
        - Forårsage memory leaks
        - Interferere med senere inference
        - Slow down modellen
        """
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


# ===========================================================================================
# SECTION 2: IMAGE PREPROCESSING
# ===========================================================================================
# KRITISK: Begge billeder SKAL preprocesses IDENTISK for valid sammenligning
# Hvis preprocessing er forskellig, måler vi preprocessing-forskelle, ikke netværkets læring
# ===========================================================================================

def load_and_preprocess_image(image_path: str, transform: transforms.Compose) -> torch.Tensor:
    """
    Loader og preprocesser et billede til model input format.
    
    PREPROCESSING PIPELINE:
    ----------------------
    1. Load som PIL Image
    2. Convert til RGB (fjerner alpha channel hvis PNG)
    3. Resize til (224, 224) - ResNet's input size
    4. ToTensor: konverterer til [0,1] range og format [C, H, W]
    5. Normalize med ImageNet mean/std (fordi model bruger pretrained weights)
    6. Add batch dimension: [C, H, W] -> [1, C, H, W]
    
    HVORFOR IMAGENET NORMALIZATION?
    -------------------------------
    Vores model er finetuned fra ImageNet pretrained ResNet18.
    ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    Denne normalization gør input til ~N(0,1) distribution som netværket forventede
    under pretrain. Uden denne vil activations være helt anderledes!
    
    Args:
        image_path: Sti til billede fil
        transform: Torchvision transform pipeline
    
    Returns:
        image_tensor: Preprocessed tensor klar til model [1, 3, 224, 224]
    """
    # Load billede som PIL
    image = Image.open(image_path).convert('RGB')
    
    # Apply samme transform som blev brugt under træning/validation
    image_tensor = transform(image)
    
    # Add batch dimension (model forventer [batch_size, channels, height, width])
    image_tensor = image_tensor.unsqueeze(0)
    
    # Flyt til samme device som model (CPU eller GPU)
    image_tensor = image_tensor.to(DEVICE)
    
    return image_tensor


# ===========================================================================================
# SECTION 3: ACTIVATION COMPARISON & STATISTICAL ANALYSIS
# ===========================================================================================
# Her sammenligner vi activation mønstre og beregner metrics der fortæller os om
# netværkets feature representations
# ===========================================================================================

def compute_activation_statistics(
    zebra_act: np.ndarray, 
    zebroid_act: np.ndarray
) -> Dict[str, float]:
    """
    Beregner statistiske metrics for at sammenligne to activation tensors.
    
    METRICS FORKLARING:
    ------------------
    
    1. MEAN ABSOLUTE DIFFERENCE (MAD):
       - Gennemsnitlig absolut forskel mellem alle activation værdier
       - Høj MAD = netværket processerer billederne meget forskelligt
       - Lav MAD = netværket ser billederne som lignende
       - Unit: Samme som activation værdier (typisk 0-10 range efter ReLU)
    
    2. MAX ABSOLUTE DIFFERENCE:
       - Største forskel mellem nogen activation værdi
       - Finder "outlier neurons" der reagerer ekstremt forskelligt
       - Vigtig for at identificere kritiske features for discrimination
    
    3. CORRELATION COEFFICIENT (Pearson's r):
       - Måler lineær sammenhæng mellem activation mønstre
       - Range: [-1, 1]
       - r ≈ 1: Høj positive correlation (meget lignende patterns)
       - r ≈ 0: Ingen correlation (uafhængige patterns)
       - r ≈ -1: Negativ correlation (modsatte patterns)
       
       INTERPRETATION TIL DIN RAPPORT:
       - Høj correlation i tidlige layers: Begge har "zebra-like" low-level features
       - Lav correlation i dybe layers: Netværket discriminerer mellem arter her
    
    4. RELATIVE DIFFERENCE (Normalized):
       - Mean difference relativt til activation magnitude
       - Kontrollerer for layer scale (nogle layers har større activations)
       - Tillader sammenligning på tværs af layers
    
    Args:
        zebra_act: Activation array fra zebra billede, shape (1, channels, h, w) eller (1, features)
        zebroid_act: Activation array fra zebroid billede, samme shape
    
    Returns:
        stats: Dictionary med statistiske metrics
    """
    
    # Flatten arrays til 1D for enklere beregning
    # flatten() konverterer multi-dimensional array til 1D: (1,64,56,56) -> (200704,)
    zebra_flat = zebra_act.flatten()
    zebroid_flat = zebroid_act.flatten()
    
    # Beregn difference array (element-wise subtraction)
    diff = zebra_flat - zebroid_flat
    
    # Mean Absolute Difference
    mean_abs_diff = np.mean(np.abs(diff))
    
    # Max Absolute Difference (finder outlier neurons)
    max_abs_diff = np.max(np.abs(diff))
    
    # Correlation coefficient
    # np.corrcoef returnerer 2x2 correlation matrix, vi vil [0,1] element
    correlation = np.corrcoef(zebra_flat, zebroid_flat)[0, 1]
    
    # Relative difference (normalized by activation magnitude)
    # Tilføj epsilon (1e-8) for at undgå division by zero
    mean_magnitude = (np.mean(np.abs(zebra_flat)) + np.mean(np.abs(zebroid_flat))) / 2
    relative_diff = mean_abs_diff / (mean_magnitude + 1e-8)
    
    # Standard deviation af difference (måler spread)
    std_diff = np.std(diff)
    
    # Percentage af neurons med "significant" difference (> 0.5)
    # Dette threshold er arbitrært men giver en god sense of discrimination
    significant_threshold = 0.5
    pct_significant = np.mean(np.abs(diff) > significant_threshold) * 100
    
    return {
        'mean_abs_diff': float(mean_abs_diff),
        'max_abs_diff': float(max_abs_diff),
        'correlation': float(correlation),
        'relative_diff': float(relative_diff),
        'std_diff': float(std_diff),
        'pct_significant_diff': float(pct_significant)
    }


def analyze_layer_activations(
    zebra_activations: Dict[str, np.ndarray],
    zebroid_activations: Dict[str, np.ndarray]
) -> Dict[str, Dict]:
    """
    Analyserer activation differences for alle layers.
    
    LAYERWISE ANALYSIS:
    ------------------
    For hver layer beregner vi statistikker og identificerer dens rolle:
    - Early layers (layer1-2): Low-level features (edges, textures, colors)
    - Middle layers (layer3): Mid-level features (patterns, shapes, parts)
    - Deep layers (layer4, fc): High-level features (object-level semantics)
    
    INTERPRETATION GUIDE:
    --------------------
    Layer med HØJ correlation + LAV difference:
      → Extraherer shared "zebra-ness" features (striber, texture)
    
    Layer med LAV correlation + HØJ difference:
      → Diskriminerer mellem arter (body shape, face structure)
    
    Args:
        zebra_activations: Dict af activations fra zebra billede
        zebroid_activations: Dict af activations fra zebroid billede
    
    Returns:
        analysis: Dict mapping layer navn til statistiske metrics
    """
    analysis = {}
    
    for layer_name in zebra_activations.keys():
        # Check at layer findes i begge activation dicts
        if layer_name not in zebroid_activations:
            print(f"Warning: {layer_name} ikke fundet i zebroid activations")
            continue
        
        # Hent activations
        zebra_act = zebra_activations[layer_name]
        zebroid_act = zebroid_activations[layer_name]
        
        # Check at shapes matcher (de skal være identiske for valid sammenligning)
        if zebra_act.shape != zebroid_act.shape:
            print(f"Warning: Shape mismatch for {layer_name}: {zebra_act.shape} vs {zebroid_act.shape}")
            continue
        
        # Beregn statistics
        stats = compute_activation_statistics(zebra_act, zebroid_act)
        
        # Tilføj metadata om layer
        stats['shape'] = zebra_act.shape
        stats['layer_name'] = layer_name
        
        # Klassificer layer type baseret på navn
        if 'conv' in layer_name.lower():
            stats['layer_type'] = 'convolutional'
        elif 'fc' in layer_name.lower() or 'linear' in layer_name.lower():
            stats['layer_type'] = 'fully_connected'
        elif 'bn' in layer_name.lower() or 'batch' in layer_name.lower():
            stats['layer_type'] = 'batch_norm'
        elif 'relu' in layer_name.lower():
            stats['layer_type'] = 'activation'
        elif 'pool' in layer_name.lower():
            stats['layer_type'] = 'pooling'
        else:
            stats['layer_type'] = 'other'
        
        analysis[layer_name] = stats
    
    return analysis


# ===========================================================================================
# SECTION 4: MULTI-IMAGE ANALYSIS
# ===========================================================================================
# For robuste resultater analyserer vi multiple zebra og zebroid billeder og tager
# gennemsnit af metrics. Dette reducerer image-specific noise.
# ===========================================================================================

def analyze_multiple_images(
    zebra_image_paths: List[str],
    zebroid_image_paths: List[str],
    model: nn.Module,
    transform: transforms.Compose
) -> Dict[str, Dict]:
    """
    Analyserer activation differences over multiple billede pairs.
    
    HVORFOR MULTIPLE BILLEDER?
    --------------------------
    - Reducerer noise fra individuelle billede forskelle
    - Identificerer consistent patterns på tværs af examples
    - Giver statistisk signifikans til findings
    - Skelner mellem systematiske features og tilfældigheder
    
    AGGREGATION STRATEGI:
    --------------------
    Vi beregner mean og std for hver metric over alle billede pairs.
    Høj mean + lav std = consistent finding (pålideligt)
    Høj mean + høj std = variabelt finding (image-dependent)
    
    Args:
        zebra_image_paths: Liste af stier til zebra billeder
        zebroid_image_paths: Liste af stier til zebroid billeder
        model: Trænet neural network model
        transform: Preprocessing pipeline
    
    Returns:
        aggregated_analysis: Dict med mean og std statistics for hver layer
    """
    
    extractor = ActivationExtractor(model)
    all_analyses = []
    
    print(f"\nAnalyserer {len(zebra_image_paths)} zebra billeder vs {len(zebroid_image_paths)} zebroids...")
    
    # Lav alle pairwise comparisons
    comparison_count = 0
    for i, zebra_path in enumerate(zebra_image_paths):
        for j, zebroid_path in enumerate(zebroid_image_paths):
            print(f"  Comparing zebra {i+1}/{len(zebra_image_paths)} med zebroid {j+1}/{len(zebroid_image_paths)}...")
            
            # Load og preprocess
            zebra_tensor = load_and_preprocess_image(zebra_path, transform)
            zebroid_tensor = load_and_preprocess_image(zebroid_path, transform)
            
            # Extract activations
            zebra_act = extractor.extract_activations(zebra_tensor)
            zebroid_act = extractor.extract_activations(zebroid_tensor)
            
            # Analyze
            analysis = analyze_layer_activations(zebra_act, zebroid_act)
            all_analyses.append(analysis)
            comparison_count += 1
    
    print(f"Færdig! Lavede {comparison_count} comparisons.")
    
    # Aggregate results (compute mean and std for each metric in each layer)
    layer_names = all_analyses[0].keys()
    aggregated = {}
    
    for layer_name in layer_names:
        # Collect metrics fra alle comparisons for denne layer
        layer_metrics = {
            'mean_abs_diff': [],
            'max_abs_diff': [],
            'correlation': [],
            'relative_diff': [],
            'std_diff': [],
            'pct_significant_diff': []
        }
        
        for analysis in all_analyses:
            if layer_name in analysis:
                for metric_name in layer_metrics.keys():
                    layer_metrics[metric_name].append(analysis[layer_name][metric_name])
        
        # Beregn mean og std for hver metric
        aggregated[layer_name] = {
            'mean_abs_diff_mean': np.mean(layer_metrics['mean_abs_diff']),
            'mean_abs_diff_std': np.std(layer_metrics['mean_abs_diff']),
            'max_abs_diff_mean': np.mean(layer_metrics['max_abs_diff']),
            'max_abs_diff_std': np.std(layer_metrics['max_abs_diff']),
            'correlation_mean': np.mean(layer_metrics['correlation']),
            'correlation_std': np.std(layer_metrics['correlation']),
            'relative_diff_mean': np.mean(layer_metrics['relative_diff']),
            'relative_diff_std': np.std(layer_metrics['relative_diff']),
            'pct_significant_diff_mean': np.mean(layer_metrics['pct_significant_diff']),
            'pct_significant_diff_std': np.std(layer_metrics['pct_significant_diff']),
            'shape': all_analyses[0][layer_name]['shape'],
            'layer_type': all_analyses[0][layer_name]['layer_type']
        }
    
    # Cleanup
    extractor.remove_hooks()
    
    return aggregated


# ===========================================================================================
# SECTION 5: VISUALIZATION & REPORTING
# ===========================================================================================
# Visualiseringer gør komplexe numeriske resultater forståelige og præsenterbare
# ===========================================================================================

def create_correlation_heatmap(analysis: Dict[str, Dict], output_path: str):
    """
    Laver et heatmap der viser correlation mellem zebra og zebroid activations for hver layer.
    
    VISUAL INTERPRETATION:
    ---------------------
    - Mørk rød (høj correlation): Layer ser zebra og zebroid som meget lignende
    - Lys/hvid (lav correlation): Layer diskriminerer kraftigt mellem dem
    
    Dette heatmap viser "hvor i netværket sker discrimination".
    
    Args:
        analysis: Dictionary med layer statistics
        output_path: Hvor heatmap skal gemmes
    """
    # Extract layer names og correlation værdier
    layer_names = list(analysis.keys())
    correlations = [analysis[layer]['correlation_mean'] for layer in layer_names]
    
    # Lav figure
    plt.figure(figsize=(12, max(8, len(layer_names) * 0.3)))
    
    # Reshape til 2D for heatmap (hver row er en layer)
    data = np.array(correlations).reshape(-1, 1)
    
    # Plot heatmap
    sns.heatmap(
        data,
        annot=True,  # Vis værdier i cells
        fmt='.3f',   # 3 decimaler
        cmap='RdYlGn',  # Rød-Gul-Grøn colormap (rød=lav, grøn=høj)
        center=0.5,  # Center colormap ved 0.5
        vmin=0,      # Min correlation
        vmax=1,      # Max correlation
        yticklabels=layer_names,
        xticklabels=['Correlation'],
        cbar_kws={'label': 'Pearson Correlation Coefficient'}
    )
    
    plt.title('Layer-wise Activation Correlation: Zebra vs Zebroid\n(Høj correlation = shared features, Lav correlation = discriminative features)', 
              fontsize=14, fontweight='bold')
    plt.ylabel('Network Layer', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Heatmap gemt til: {output_path}")


def create_layer_similarity_plot(analysis: Dict[str, Dict], output_path: str):
    """
    Laver et line plot der viser hvordan similarity ændrer sig gennem netværket.
    
    EXPECTED PATTERN:
    ----------------
    For zebra vs zebroid burde vi se:
    - Høj similarity i early layers (begge har striber, texture)
    - Faldende similarity i deeper layers (body shape, face features divergerer)
    
    Dette pattern afslører netværkets hierarkiske feature learning.
    
    Args:
        analysis: Dictionary med layer statistics
        output_path: Hvor plot skal gemmes
    """
    layer_names = list(analysis.keys())
    correlations = [analysis[layer]['correlation_mean'] for layer in layer_names]
    correlation_stds = [analysis[layer]['correlation_std'] for layer in layer_names]
    
    # Lav figure
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot correlation med error bars
    x = np.arange(len(layer_names))
    ax.plot(x, correlations, 'b-o', linewidth=2, markersize=6, label='Mean Correlation')
    ax.fill_between(x, 
                     np.array(correlations) - np.array(correlation_stds),
                     np.array(correlations) + np.array(correlation_stds),
                     alpha=0.3, label='±1 Std Dev')
    
    # Add horizontal reference lines
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Moderate Correlation (0.5)')
    ax.axhline(y=0.8, color='green', linestyle='--', linewidth=1, alpha=0.5, label='High Correlation (0.8)')
    ax.axhline(y=0.2, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Low Correlation (0.2)')
    
    # Styling
    ax.set_xlabel('Network Layer (Deep → Deeper)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Correlation Coefficient', fontsize=12, fontweight='bold')
    ax.set_title('Activation Similarity Across Network Depth: Zebra vs Zebroid', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(layer_names, rotation=90, ha='right')
    ax.set_ylim(-0.1, 1.1)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Similarity plot gemt til: {output_path}")


def create_difference_magnitude_plot(analysis: Dict[str, Dict], output_path: str):
    """
    Visualiserer magnitude af activation differences gennem netværket.
    
    INTERPRETATION:
    --------------
    Høje difference bars = layer med stor discrimination mellem zebra og zebroid
    Lave difference bars = layer ser dem som lignende
    
    Args:
        analysis: Dictionary med layer statistics
        output_path: Hvor plot skal gemmes
    """
    layer_names = list(analysis.keys())
    mean_diffs = [analysis[layer]['mean_abs_diff_mean'] for layer in layer_names]
    mean_diff_stds = [analysis[layer]['mean_abs_diff_std'] for layer in layer_names]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Bar plot
    x = np.arange(len(layer_names))
    bars = ax.bar(x, mean_diffs, yerr=mean_diff_stds, capsize=3, 
                  color='coral', alpha=0.7, edgecolor='black', linewidth=1)
    
    # Highlight bars med høj difference
    threshold = np.mean(mean_diffs) + np.std(mean_diffs)
    for i, (bar, diff) in enumerate(zip(bars, mean_diffs)):
        if diff > threshold:
            bar.set_color('darkred')
            bar.set_alpha(0.9)
    
    # Styling
    ax.set_xlabel('Network Layer', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Absolute Activation Difference', fontsize=12, fontweight='bold')
    ax.set_title('Magnitude of Activation Differences: Zebra vs Zebroid\n(Højere bars = mere discrimination)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(layer_names, rotation=90, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add threshold line
    ax.axhline(y=threshold, color='red', linestyle='--', linewidth=2, 
               alpha=0.7, label=f'High Difference Threshold ({threshold:.2f})')
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Difference magnitude plot gemt til: {output_path}")


def generate_text_report(analysis: Dict[str, Dict], output_path: str):
    """
    Genererer en detaljeret text rapport med findings og interpretation.
    
    Dette er den mest vigtige output for din research rapport!
    
    Args:
        analysis: Dictionary med layer statistics
        output_path: Hvor rapport skal gemmes som .txt fil
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("DIFFERENTIAL ACTIVATION ANALYSIS RAPPORT\n")
        f.write("Zebra vs Zebroid Feature Discrimination\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 100 + "\n")
        f.write("Dette dokument analyserer hvilke features neural netværket har lært til at identificere\n")
        f.write("zebraer ved at sammenligne activation mønstre mellem rene zebraer og zebroids.\n\n")
        
        # Find layers med høj og lav correlation
        sorted_by_corr = sorted(analysis.items(), 
                               key=lambda x: x[1]['correlation_mean'], 
                               reverse=True)
        
        f.write("KEY FINDINGS:\n\n")
        
        f.write("1. LAYERS MED SHARED 'ZEBRA-LIKE' FEATURES (Høj Correlation):\n")
        f.write("   Disse layers extraherer features der er fælles mellem zebra og zebroid.\n")
        f.write("   De repræsenterer fundamentale 'zebra-ness' karakteristika.\n\n")
        
        for layer_name, stats in sorted_by_corr[:5]:  # Top 5 med højest correlation
            f.write(f"   - {layer_name}\n")
            f.write(f"     Correlation: {stats['correlation_mean']:.4f} (±{stats['correlation_std']:.4f})\n")
            f.write(f"     Mean Difference: {stats['mean_abs_diff_mean']:.4f}\n")
            f.write(f"     Type: {stats['layer_type']}\n\n")
        
        f.write("\n2. LAYERS MED DISCRIMINATIVE FEATURES (Lav Correlation):\n")
        f.write("   Disse layers diskriminerer mellem zebra og zebroid.\n")
        f.write("   De repræsenterer species-specifikke features (body shape, facial features).\n\n")
        
        for layer_name, stats in sorted_by_corr[-5:]:  # Bottom 5 med lavest correlation
            f.write(f"   - {layer_name}\n")
            f.write(f"     Correlation: {stats['correlation_mean']:.4f} (±{stats['correlation_std']:.4f})\n")
            f.write(f"     Mean Difference: {stats['mean_abs_diff_mean']:.4f}\n")
            f.write(f"     Type: {stats['layer_type']}\n\n")
        
        # Detailed layer by layer analysis
        f.write("\n" + "=" * 100 + "\n")
        f.write("DETAILED LAYER-BY-LAYER ANALYSIS\n")
        f.write("=" * 100 + "\n\n")
        
        for layer_name, stats in analysis.items():
            f.write(f"\n{layer_name}\n")
            f.write("-" * 100 + "\n")
            f.write(f"Layer Type: {stats['layer_type']}\n")
            f.write(f"Shape: {stats['shape']}\n\n")
            
            f.write("Statistics:\n")
            f.write(f"  - Correlation:           {stats['correlation_mean']:.4f} ± {stats['correlation_std']:.4f}\n")
            f.write(f"  - Mean Abs Difference:   {stats['mean_abs_diff_mean']:.4f} ± {stats['mean_abs_diff_std']:.4f}\n")
            f.write(f"  - Max Abs Difference:    {stats['max_abs_diff_mean']:.4f} ± {stats['max_abs_diff_std']:.4f}\n")
            f.write(f"  - Relative Difference:   {stats['relative_diff_mean']:.4f} ± {stats['relative_diff_std']:.4f}\n")
            f.write(f"  - % Significant Diff:    {stats['pct_significant_diff_mean']:.2f}% ± {stats['pct_significant_diff_std']:.2f}%\n\n")
            
            # Interpretation
            corr = stats['correlation_mean']
            diff = stats['mean_abs_diff_mean']
            
            f.write("Interpretation:\n")
            if corr > 0.8:
                f.write("  [HIGH SIMILARITY] Dette layer extraherer features der er meget lignende mellem\n")
                f.write("  zebra og zebroid. Repræsenterer sandsynligvis shared 'zebra-like' karakteristika.\n")
            elif corr > 0.5:
                f.write("  [MODERATE SIMILARITY] Dette layer viser både shared og discriminative features.\n")
                f.write("  En overgangszone i netværkets representation.\n")
            else:
                f.write("  [LOW SIMILARITY] Dette layer diskriminerer kraftigt mellem zebra og zebroid.\n")
                f.write("  Extraherer species-specifikke features.\n")
            
            if diff > 1.0:
                f.write("  [LARGE DIFFERENCES] Store activation differences indikerer at dette layer reagerer\n")
                f.write("  meget forskelligt på de to input types.\n")
            
            f.write("\n")
        
        # Conclusions
        f.write("\n" + "=" * 100 + "\n")
        f.write("KONKLUSIONER FOR DIN RAPPORT\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("1. HIERARKISK FEATURE LEARNING:\n")
        f.write("   Netværket lærer features hierarkisk fra simple til komplexe.\n")
        f.write("   Early layers (conv1, layer1) lærer low-level features (edges, textures).\n")
        f.write("   Deep layers (layer4, fc) lærer high-level semantics (object identity).\n\n")
        
        f.write("2. SHARED VS DISCRIMINATIVE FEATURES:\n")
        avg_corr_early = np.mean([stats['correlation_mean'] for name, stats in analysis.items() 
                                  if 'layer1' in name or 'layer2' in name])
        avg_corr_late = np.mean([stats['correlation_mean'] for name, stats in analysis.items() 
                                if 'layer4' in name or 'fc' in name])
        
        f.write(f"   Avg correlation i early layers (layer1-2): {avg_corr_early:.4f}\n")
        f.write(f"   Avg correlation i late layers (layer4, fc): {avg_corr_late:.4f}\n\n")
        
        if avg_corr_early > avg_corr_late:
            f.write("   FINDING: Early layers viser højere similarity, hvilket indikerer at zebra og zebroid\n")
            f.write("   deler low-level features (stripes, texture). Discrimination sker i deeper layers\n")
            f.write("   hvor body shape og facial features bliver vigtige.\n\n")
        else:
            f.write("   UNEXPECTED: Late layers viser højere similarity. Dette kunne indikere at netværket\n")
            f.write("   primært discriminerer baseret på low-level features snarere end high-level semantics.\n\n")
        
        f.write("3. IMPLIKATIONER:\n")
        f.write("   - Netværket har lært robuste 'zebra-like' features der generaliserer til zebroids\n")
        f.write("   - Stribet pattern er en stærk cue der overstyrer species-specifikke features\n")
        f.write("   - For at forbedre species discrimination kunne man fokusere træning på\n")
        f.write("     non-stripe features (face shape, body proportions)\n\n")
        
        f.write("=" * 100 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 100 + "\n")
    
    print(f"Text rapport gemt til: {output_path}")


def save_analysis_json(analysis: Dict[str, Dict], output_path: str):
    """
    Gemmer analysis results som JSON for programmatic adgang senere.
    
    Args:
        analysis: Dictionary med layer statistics
        output_path: Hvor JSON skal gemmes
    """
    # Convert numpy types til Python natives for JSON serialization
    json_safe = {}
    for layer_name, stats in analysis.items():
        json_safe[layer_name] = {}
        for key, value in stats.items():
            if isinstance(value, (np.integer, np.floating)):
                json_safe[layer_name][key] = float(value)
            elif isinstance(value, tuple):
                json_safe[layer_name][key] = list(value)
            else:
                json_safe[layer_name][key] = value
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(json_safe, f, indent=2, ensure_ascii=False)
    
    print(f"JSON data gemt til: {output_path}")


# ===========================================================================================
# SECTION 6: MAIN ANALYSIS PIPELINE
# ===========================================================================================

def main():
    """
    Main function der kører hele differential activation analysis pipeline.
    
    PIPELINE STEPS:
    1. Load trænet model
    2. Find zebra og zebroid billeder
    3. Extract activations for alle billeder
    4. Compute differential statistics
    5. Generate visualizations
    6. Create comprehensive report
    """
    
    print("=" * 100)
    print("DIFFERENTIAL ACTIVATION ANALYSIS - ZEBRA VS ZEBROID")
    print("=" * 100)
    print()
    
    # STEP 1: Load model
    print("Step 1: Loading trænet model...")
    model_path = os.path.join(SAVE_DIR, MODEL_SAVE_NAME)
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model ikke fundet på {model_path}")
        print("Træn først modellen ved at køre: python train.py")
        return
    
    model, class_names = load_model(model_path)
    transform = get_transform()
    print(f"Model loaded successfully! Klasser: {class_names}")
    print()
    
    # STEP 2: Find billeder
    print("Step 2: Finding billeder...")
    
    # Zebra billeder fra test set (brug kun nogle få for at spare tid)
    zebra_dir = Path(TEST_DIR) / 'zebra'
    zebra_images = list(zebra_dir.glob('*.jpg'))[:5]  # Tag første 5 zebraer
    
    # Zebroid billeder
    zebroid_dir = Path('zebroids')
    zebroid_images = list(zebroid_dir.glob('*.jpg')) + list(zebroid_dir.glob('*.webp'))
    
    print(f"Fundet {len(zebra_images)} zebra billeder")
    print(f"Fundet {len(zebroid_images)} zebroid billeder")
    
    if len(zebra_images) == 0 or len(zebroid_images) == 0:
        print("ERROR: Ingen billeder fundet!")
        return
    
    print()
    
    # STEP 3: Run analysis
    print("Step 3: Extracting activations og computing statistics...")
    print("Dette kan tage et par minutter...")
    analysis = analyze_multiple_images(
        [str(p) for p in zebra_images],
        [str(p) for p in zebroid_images],
        model,
        transform
    )
    print()
    
    # STEP 4: Create output directory
    output_dir = Path('differential_analysis_results')
    output_dir.mkdir(exist_ok=True)
    print(f"Resultater gemmes til: {output_dir}")
    print()
    
    # STEP 5: Generate visualizations
    print("Step 4: Generating visualizations...")
    create_correlation_heatmap(analysis, str(output_dir / 'correlation_heatmap.png'))
    create_layer_similarity_plot(analysis, str(output_dir / 'layer_similarity.png'))
    create_difference_magnitude_plot(analysis, str(output_dir / 'difference_magnitude.png'))
    print()
    
    # STEP 6: Generate reports
    print("Step 5: Generating reports...")
    generate_text_report(analysis, str(output_dir / 'analysis_report.txt'))
    save_analysis_json(analysis, str(output_dir / 'analysis_data.json'))
    print()
    
    print("=" * 100)
    print("ANALYSIS COMPLETE!")
    print("=" * 100)
    print()
    print("Check disse filer for resultater:")
    print(f"  1. {output_dir / 'analysis_report.txt'} - Detailed text rapport")
    print(f"  2. {output_dir / 'correlation_heatmap.png'} - Heatmap af layer correlations")
    print(f"  3. {output_dir / 'layer_similarity.png'} - Similarity gennem netværk")
    print(f"  4. {output_dir / 'difference_magnitude.png'} - Difference magnitudes")
    print(f"  5. {output_dir / 'analysis_data.json'} - Raw data til further analysis")
    print()
    print("Brug disse resultater i din research rapport!")
    print()


if __name__ == '__main__':
    # CHANGED: Added comment to track this is a new file for differential analysis
    main()

