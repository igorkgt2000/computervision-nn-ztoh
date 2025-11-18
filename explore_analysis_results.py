"""
EXAMPLE SCRIPT: How to explore the differential activation analysis results

Dette script viser hvordan du kan loade og analysere resultaterne fra
differential_activation_analysis.py for custom analysis.

Du kan bruge dette som udgangspunkt for at:
- Lave dine egne visualizations
- Compute ekstra metrics
- Fokusere på specifikke layers
- Compare multiple runs
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ===========================================================================================
# LOAD RESULTS
# ===========================================================================================

def load_analysis_results(json_path='differential_analysis_results/analysis_data.json'):
    """
    Loader analysis resultaterne fra JSON fil.
    
    Returns:
        data: Dictionary med layer statistics
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


# ===========================================================================================
# EXAMPLE ANALYSES
# ===========================================================================================

def find_most_discriminative_layers(data, top_n=5):
    """
    Find de layers med lavest correlation (mest discriminative).
    
    Args:
        data: Analysis results dictionary
        top_n: Hvor mange top layers at vise
    """
    print(f"\n{'='*80}")
    print(f"TOP {top_n} MEST DISCRIMINATIVE LAYERS (Lavest Correlation)")
    print(f"{'='*80}\n")
    
    # Sort layers by correlation (ascending)
    sorted_layers = sorted(data.items(), 
                          key=lambda x: x[1]['correlation_mean'])
    
    for i, (layer_name, stats) in enumerate(sorted_layers[:top_n], 1):
        print(f"{i}. {layer_name}")
        print(f"   Correlation: {stats['correlation_mean']:.4f} (±{stats['correlation_std']:.4f})")
        print(f"   Mean Diff:   {stats['mean_abs_diff_mean']:.4f}")
        print(f"   Type:        {stats['layer_type']}")
        print()


def find_most_similar_layers(data, top_n=5):
    """
    Find de layers med højest correlation (mest similar).
    
    Args:
        data: Analysis results dictionary
        top_n: Hvor mange top layers at vise
    """
    print(f"\n{'='*80}")
    print(f"TOP {top_n} MEST SIMILAR LAYERS (Højest Correlation)")
    print(f"{'='*80}\n")
    
    # Sort layers by correlation (descending)
    sorted_layers = sorted(data.items(), 
                          key=lambda x: x[1]['correlation_mean'],
                          reverse=True)
    
    for i, (layer_name, stats) in enumerate(sorted_layers[:top_n], 1):
        print(f"{i}. {layer_name}")
        print(f"   Correlation: {stats['correlation_mean']:.4f} (±{stats['correlation_std']:.4f})")
        print(f"   Mean Diff:   {stats['mean_abs_diff_mean']:.4f}")
        print(f"   Type:        {stats['layer_type']}")
        print()


def analyze_by_layer_type(data):
    """
    Grupperer results by layer type og viser gennemsnitlig statistics.
    
    Viser om visse layer typer generelt discriminerer mere end andre.
    """
    print(f"\n{'='*80}")
    print(f"ANALYSIS BY LAYER TYPE")
    print(f"{'='*80}\n")
    
    # Group by layer type
    layer_types = {}
    for layer_name, stats in data.items():
        layer_type = stats['layer_type']
        if layer_type not in layer_types:
            layer_types[layer_type] = []
        layer_types[layer_type].append(stats)
    
    # Compute average statistics for each type
    print(f"{'Layer Type':<20} {'Count':<8} {'Avg Correlation':<18} {'Avg Diff'}")
    print(f"{'-'*80}")
    
    for layer_type, stats_list in sorted(layer_types.items()):
        avg_corr = np.mean([s['correlation_mean'] for s in stats_list])
        avg_diff = np.mean([s['mean_abs_diff_mean'] for s in stats_list])
        count = len(stats_list)
        
        print(f"{layer_type:<20} {count:<8} {avg_corr:.4f}            {avg_diff:.4f}")
    
    print()


def compare_layer_groups(data):
    """
    Sammenligner correlation mellem layer groups (early vs mid vs late).
    
    Viser hvor i netværket discrimination primært sker.
    """
    print(f"\n{'='*80}")
    print(f"COMPARISON: EARLY vs MID vs LATE LAYERS")
    print(f"{'='*80}\n")
    
    # Categorize layers
    early_layers = []  # layer1
    mid_layers = []    # layer2-3
    late_layers = []   # layer4, fc
    
    for layer_name, stats in data.items():
        if 'layer1' in layer_name:
            early_layers.append(stats['correlation_mean'])
        elif 'layer2' in layer_name or 'layer3' in layer_name:
            mid_layers.append(stats['correlation_mean'])
        elif 'layer4' in layer_name or 'fc' in layer_name:
            late_layers.append(stats['correlation_mean'])
    
    # Compute statistics
    groups = {
        'Early Layers (layer1)': early_layers,
        'Mid Layers (layer2-3)': mid_layers,
        'Late Layers (layer4, fc)': late_layers
    }
    
    for group_name, correlations in groups.items():
        if correlations:
            mean_corr = np.mean(correlations)
            std_corr = np.std(correlations)
            min_corr = np.min(correlations)
            max_corr = np.max(correlations)
            
            print(f"{group_name}")
            print(f"  Mean Correlation: {mean_corr:.4f} (±{std_corr:.4f})")
            print(f"  Range: [{min_corr:.4f}, {max_corr:.4f}]")
            print(f"  N layers: {len(correlations)}")
            print()
    
    # Interpretation
    print("INTERPRETATION:")
    avg_early = np.mean(early_layers) if early_layers else 0
    avg_late = np.mean(late_layers) if late_layers else 0
    
    if avg_late > avg_early:
        print("  Late layers show HIGHER correlation than early layers.")
        print("  -> Network sees zebra and zebroid as similar at high-level semantic layer.")
        print("  -> Suggests stripe patterns dominate the learned representation.")
    else:
        print("  Early layers show HIGHER correlation than late layers.")
        print("  -> Network discriminates at high-level semantic layer.")
        print("  -> Suggests species-specific features dominate the learned representation.")
    print()


def plot_correlation_distribution(data, save_path='differential_analysis_results/correlation_distribution.png'):
    """
    Laver histogram af correlation værdier for at se overall distribution.
    """
    correlations = [stats['correlation_mean'] for stats in data.values()]
    
    plt.figure(figsize=(10, 6))
    plt.hist(correlations, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    plt.xlabel('Correlation Coefficient', fontsize=12, fontweight='bold')
    plt.ylabel('Number of Layers', fontsize=12, fontweight='bold')
    plt.title('Distribution of Layer Correlations (Zebra vs Zebroid)', 
              fontsize=14, fontweight='bold')
    plt.axvline(x=np.mean(correlations), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(correlations):.3f}')
    plt.axvline(x=0.5, color='gray', linestyle='--', 
                linewidth=1, alpha=0.5, label='Threshold: 0.5')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nHistogram saved to: {save_path}")


def identify_transition_layers(data, threshold=0.5):
    """
    Identificerer "transition layers" hvor correlation skifter fra høj til lav.
    
    Disse layers er interessante fordi de repræsenterer overgangen fra
    shared features til discriminative features.
    
    Args:
        data: Analysis results
        threshold: Correlation threshold for at definere transition
    """
    print(f"\n{'='*80}")
    print(f"TRANSITION LAYERS (Around correlation = {threshold})")
    print(f"{'='*80}\n")
    print("Layers omkring threshold er 'transition zones' mellem shared og discriminative features.\n")
    
    transition_layers = []
    for layer_name, stats in data.items():
        corr = stats['correlation_mean']
        # Find layers within ±0.15 of threshold
        if abs(corr - threshold) < 0.15:
            transition_layers.append((layer_name, corr, stats['mean_abs_diff_mean']))
    
    # Sort by correlation
    transition_layers.sort(key=lambda x: x[1])
    
    for layer_name, corr, diff in transition_layers:
        print(f"  {layer_name:<40} | Corr: {corr:.4f} | Diff: {diff:.4f}")
    
    print(f"\nFandt {len(transition_layers)} transition layers.")
    print()


# ===========================================================================================
# MAIN
# ===========================================================================================

def main():
    """
    Kør alle example analyses.
    """
    print("="*80)
    print("EXPLORING DIFFERENTIAL ACTIVATION ANALYSIS RESULTS")
    print("="*80)
    
    # Load data
    data = load_analysis_results()
    print(f"\nLoaded analysis data for {len(data)} layers.")
    
    # Run analyses
    find_most_discriminative_layers(data, top_n=5)
    find_most_similar_layers(data, top_n=5)
    analyze_by_layer_type(data)
    compare_layer_groups(data)
    identify_transition_layers(data, threshold=0.5)
    plot_correlation_distribution(data)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nYou can modify this script to create custom analyses!")
    print("Check the functions above for examples of how to work with the data.")
    print()


if __name__ == '__main__':
    main()

