"""
Quantum Kernel Utilities for Fraud Detection
Phase 2: Quantum Feature Maps and Kernel Computation

This module provides reusable functions for:
- Loading preprocessed data
- Creating quantum feature maps
- Computing quantum kernels
- Caching kernel matrices
- Visualization utilities
"""

import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import rbf_kernel

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit_aer import AerSimulator
from qiskit_machine_learning.kernels import FidelityQuantumKernel


def load_preprocessed_data(filepath: str = 'processed_fraud_data.pkl') -> Dict[str, Any]:
    """
    Load preprocessed data from Phase 1.
    
    Args:
        filepath: Path to the preprocessed data pickle file
        
    Returns:
        Dictionary containing X_train, X_test, y_train, y_test, scaler, feature_names
    """
    print(f"Loading preprocessed data from '{filepath}'...")
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    print(f"✓ Data loaded successfully")
    print(f"  Train samples: {data['X_train'].shape[0]}")
    print(f"  Test samples: {data['X_test'].shape[0]}")
    print(f"  Features: {data['X_train'].shape[1]}")
    
    return data


def sample_data_for_kernel(X_train: np.ndarray, y_train: np.ndarray,
                           X_test: np.ndarray, y_test: np.ndarray,
                           train_size: int = 2000, test_size: int = 500,
                           random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create stratified samples for kernel computation.
    Quantum kernel computation is expensive, so we use smaller samples.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        train_size: Number of training samples for kernel
        test_size: Number of test samples for kernel
        random_state: Random seed for reproducibility
        
    Returns:
        X_train_sample, y_train_sample, X_test_sample, y_test_sample
    """
    print(f"\nCreating stratified samples for quantum kernel computation...")
    print(f"  Original train size: {X_train.shape[0]}")
    print(f"  Original test size: {X_test.shape[0]}")
    
    # Sample training data (stratified)
    X_train_sample, _, y_train_sample, _ = train_test_split(
        X_train, y_train,
        train_size=train_size,
        stratify=y_train,
        random_state=random_state
    )
    
    # Sample test data (stratified)
    X_test_sample, _, y_test_sample, _ = train_test_split(
        X_test, y_test,
        train_size=test_size,
        stratify=y_test,
        random_state=random_state
    )
    
    print(f"  Sampled train size: {X_train_sample.shape[0]}")
    print(f"  Sampled test size: {X_test_sample.shape[0]}")
    print(f"  Train class distribution: {np.bincount(y_train_sample.astype(int))}")
    print(f"  Test class distribution: {np.bincount(y_test_sample.astype(int))}")
    
    return X_train_sample, y_train_sample, X_test_sample, y_test_sample


def create_quantum_feature_map(feature_dimension: int = 10, 
                               reps: int = 2,
                               entanglement: str = 'full') -> ZZFeatureMap:
    """
    Create a ZZ Feature Map for quantum kernel.
    
    Args:
        feature_dimension: Number of features (qubits)
        reps: Number of repetitions
        entanglement: Entanglement pattern ('full', 'linear', 'circular')
        
    Returns:
        ZZFeatureMap circuit
    """
    print(f"\nCreating Quantum Feature Map...")
    print(f"  Feature dimension: {feature_dimension}")
    print(f"  Repetitions: {reps}")
    print(f"  Entanglement: {entanglement}")
    
    # Create feature map without data_map_func (uses default self_product)
    feature_map = ZZFeatureMap(
        feature_dimension=feature_dimension,
        reps=reps,
        entanglement=entanglement
    )
    
    print(f"✓ Feature map created")
    print(f"  Circuit depth: {feature_map.depth()}")
    print(f"  Number of parameters: {feature_map.num_parameters}")
    
    return feature_map


def compute_quantum_kernel(feature_map: ZZFeatureMap,
                           X_train: np.ndarray,
                           X_test: Optional[np.ndarray] = None,
                           use_simulator: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Compute quantum kernel matrices using Qiskit.
    
    Args:
        feature_map: Quantum feature map circuit
        X_train: Training data
        X_test: Test data (optional)
        use_simulator: Use AerSimulator (True) or real backend (False)
        
    Returns:
        (train_kernel, test_kernel) - kernel matrices
    """
    print(f"\nComputing Quantum Kernels...")
    
    # Setup backend
    if use_simulator:
        backend = AerSimulator()
        print(f"  Backend: AerSimulator (local)")
    else:
        raise NotImplementedError("Real quantum backend not implemented. Use simulator.")
    
    # Create quantum kernel
    quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)
    
    # Compute training kernel
    print(f"  Computing train kernel ({X_train.shape[0]}×{X_train.shape[0]})...")
    print(f"    This may take 10-15 minutes...")
    train_kernel = quantum_kernel.evaluate(x_vec=X_train)
    print(f"  ✓ Train kernel computed: shape {train_kernel.shape}")
    
    # Compute test kernel if provided
    test_kernel = None
    if X_test is not None:
        print(f"  Computing test kernel ({X_test.shape[0]}×{X_train.shape[0]})...")
        print(f"    This may take 3-5 minutes...")
        test_kernel = quantum_kernel.evaluate(x_vec=X_test, y_vec=X_train)
        print(f"  ✓ Test kernel computed: shape {test_kernel.shape}")
    
    return train_kernel, test_kernel


def save_kernel_matrix(kernel: np.ndarray, filepath: str, metadata: Optional[Dict] = None):
    """
    Save kernel matrix to disk with optional metadata.
    
    Args:
        kernel: Kernel matrix to save
        filepath: Output filepath (.npy)
        metadata: Optional metadata dictionary
    """
    print(f"\nSaving kernel matrix to '{filepath}'...")
    np.save(filepath, kernel)
    print(f"✓ Kernel saved: {kernel.shape}")
    
    # Save metadata if provided
    if metadata is not None:
        metadata_path = filepath.replace('.npy', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ Metadata saved to '{metadata_path}'")


def load_kernel_matrix(filepath: str) -> np.ndarray:
    """
    Load kernel matrix from disk.
    
    Args:
        filepath: Path to kernel matrix (.npy)
        
    Returns:
        Loaded kernel matrix
    """
    print(f"Loading kernel matrix from '{filepath}'...")
    kernel = np.load(filepath)
    print(f"✓ Kernel loaded: shape {kernel.shape}")
    return kernel


def visualize_circuit(feature_map: ZZFeatureMap, 
                     sample_data: Optional[np.ndarray] = None,
                     save_path: str = 'circuit_diagram.png'):
    """
    Visualize quantum circuit for a sample.
    
    Args:
        feature_map: Quantum feature map
        sample_data: Optional sample data to bind (uses random if None)
        save_path: Path to save the figure
    """
    print(f"\nVisualizing quantum circuit...")
    
    # Create circuit with sample data
    if sample_data is not None:
        circuit = feature_map.assign_parameters(sample_data)
    else:
        # Use dummy parameters
        circuit = feature_map
    
    # Try matplotlib drawing first
    try:
        fig = plt.figure(figsize=(16, 8))
        circuit.draw(output='mpl', style='iqp', fold=-1)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Circuit diagram saved to '{save_path}'")
        plt.close()
    except Exception as e:
        print(f"  Warning: Could not create matplotlib diagram: {e}")
        print(f"  Falling back to text representation...")
        
        # Save text representation instead
        text_path = save_path.replace('.png', '.txt')
        with open(text_path, 'w') as f:
            f.write(str(circuit.draw(output='text', fold=-1)))
        print(f"✓ Circuit text saved to '{text_path}'")
        print(f"  To enable PNG diagrams, install: pip install pylatexenc")


def visualize_kernel_heatmap(kernel: np.ndarray, 
                             labels: Optional[np.ndarray] = None,
                             title: str = 'Quantum Kernel Matrix',
                             save_path: str = 'kernel_heatmap.png',
                             figsize: Tuple[int, int] = (10, 8)):
    """
    Visualize kernel matrix as heatmap.
    
    Args:
        kernel: Kernel matrix
        labels: Optional class labels for color coding
        title: Plot title
        save_path: Path to save the figure
        figsize: Figure size
    """
    print(f"\nVisualizing kernel heatmap...")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(kernel, cmap='viridis', square=True, 
                cbar_kws={'label': 'Kernel Value'},
                xticklabels=False, yticklabels=False, ax=ax)
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Sample Index', fontsize=12)
    ax.set_ylabel('Sample Index', fontsize=12)
    
    # Add class separation lines if labels provided
    if labels is not None:
        # Find class boundaries
        sorted_indices = np.argsort(labels)
        boundaries = np.where(np.diff(labels[sorted_indices]) != 0)[0] + 1
        
        for boundary in boundaries:
            ax.axhline(y=boundary, color='red', linewidth=2, linestyle='--', alpha=0.5)
            ax.axvline(x=boundary, color='red', linewidth=2, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Kernel heatmap saved to '{save_path}'")
    plt.close()


def compare_kernels(quantum_kernel: np.ndarray,
                   X_data: np.ndarray,
                   labels: Optional[np.ndarray] = None,
                   gamma: float = 0.1,
                   save_path: str = 'kernel_comparison.png'):
    """
    Compare quantum kernel with classical RBF kernel.
    
    Args:
        quantum_kernel: Quantum kernel matrix
        X_data: Original data for computing RBF kernel
        labels: Optional class labels
        gamma: RBF kernel gamma parameter
        save_path: Path to save the figure
    """
    print(f"\nComparing quantum kernel with RBF kernel...")
    
    # Compute RBF kernel
    rbf_kernel_matrix = rbf_kernel(X_data, gamma=gamma)
    
    # Create comparison plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Quantum kernel
    sns.heatmap(quantum_kernel, cmap='viridis', square=True, ax=axes[0],
                xticklabels=False, yticklabels=False, cbar_kws={'label': 'Value'})
    axes[0].set_title('Quantum Kernel', fontsize=14, fontweight='bold')
    
    # RBF kernel
    sns.heatmap(rbf_kernel_matrix, cmap='viridis', square=True, ax=axes[1],
                xticklabels=False, yticklabels=False, cbar_kws={'label': 'Value'})
    axes[1].set_title('RBF Kernel (γ={})'.format(gamma), fontsize=14, fontweight='bold')
    
    # Difference
    difference = quantum_kernel - rbf_kernel_matrix
    sns.heatmap(difference, cmap='RdBu_r', center=0, square=True, ax=axes[2],
                xticklabels=False, yticklabels=False, cbar_kws={'label': 'Difference'})
    axes[2].set_title('Difference (Quantum - RBF)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Kernel comparison saved to '{save_path}'")
    
    # Print statistics
    print(f"\n  Kernel Statistics:")
    print(f"    Quantum - Mean: {quantum_kernel.mean():.4f}, Std: {quantum_kernel.std():.4f}")
    print(f"    RBF     - Mean: {rbf_kernel_matrix.mean():.4f}, Std: {rbf_kernel_matrix.std():.4f}")
    print(f"    Difference - Mean: {difference.mean():.4f}, Std: {difference.std():.4f}")
    
    plt.close()


def verify_kernel_properties(kernel: np.ndarray, name: str = "Kernel") -> Dict[str, Any]:
    """
    Verify mathematical properties of kernel matrix.
    
    Args:
        kernel: Kernel matrix to verify
        name: Name for reporting
        
    Returns:
        Dictionary of verification results
    """
    print(f"\nVerifying {name} properties...")
    
    results = {}
    
    # Check symmetry
    is_symmetric = np.allclose(kernel, kernel.T)
    results['symmetric'] = is_symmetric
    print(f"  Symmetric: {is_symmetric}")
    
    # Check positive semi-definite (all eigenvalues >= 0)
    eigenvalues = np.linalg.eigvalsh(kernel)
    min_eigenvalue = eigenvalues.min()
    is_psd = min_eigenvalue >= -1e-10  # Small tolerance for numerical errors
    results['positive_semi_definite'] = is_psd
    results['min_eigenvalue'] = float(min_eigenvalue)
    print(f"  Positive Semi-Definite: {is_psd}")
    print(f"  Min Eigenvalue: {min_eigenvalue:.6e}")
    
    # Check diagonal (should be close to 1 for normalized kernels)
    diagonal = np.diag(kernel)
    results['diagonal_mean'] = float(diagonal.mean())
    results['diagonal_std'] = float(diagonal.std())
    print(f"  Diagonal - Mean: {diagonal.mean():.4f}, Std: {diagonal.std():.4f}")
    
    # Overall statistics
    results['mean'] = float(kernel.mean())
    results['std'] = float(kernel.std())
    results['min'] = float(kernel.min())
    results['max'] = float(kernel.max())
    
    print(f"  Overall - Mean: {kernel.mean():.4f}, Std: {kernel.std():.4f}")
    print(f"  Range: [{kernel.min():.4f}, {kernel.max():.4f}]")
    
    return results
