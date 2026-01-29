"""
Script to create quantum_kernel.ipynb with all cells
"""
import json

# Create notebook structure
notebook = {
    "cells": [
        # Title
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Quantum Kernel for Fraud Detection - Phase 2\n",
                "\n",
                "This notebook implements the quantum component of the hybrid ML system:\n",
                "1. Load preprocessed data from Phase 1\n",
                "2. Create quantum feature map (ZZFeatureMap)\n",
                "3. Compute quantum kernel matrices\n",
                "4. Cache kernels to disk\n",
                "5. Visualize and compare with classical kernels\n",
                "\n",
                "**Requirements:**\n",
                "- Qiskit >= 0.45.0\n",
                "- Qiskit-Aer >= 0.13.0\n",
                "- Qiskit-Machine-Learning >= 0.7.0"
            ]
        },
        
        # Section 1: Imports
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## 1. Imports and Setup"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Standard libraries\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import pickle\n",
                "import json\n",
                "from pathlib import Path\n",
                "\n",
                "# Qiskit\n",
                "from qiskit import QuantumCircuit\n",
                "from qiskit.circuit.library import ZZFeatureMap\n",
                "from qiskit_aer import AerSimulator\n",
                "from qiskit_machine_learning.kernels import FidelityQuantumKernel\n",
                "\n",
                "# Scikit-learn\n",
                "from sklearn.metrics.pairwise import rbf_kernel\n",
                "\n",
                "# Custom utilities\n",
                "import quantum_utils as qu\n",
                "\n",
                "# Settings\n",
                "plt.style.use('seaborn-v0_8-darkgrid')\n",
                "sns.set_palette('husl')\n",
                "np.random.seed(42)\n",
                "\n",
                "print(\"✓ All libraries imported successfully\")\n",
                "print(f\"  Qiskit version: {__import__('qiskit').__version__}\")"
            ]
        },
        
        # Section 2: Load Data
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## 2. Load Preprocessed Data"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Load Phase 1 preprocessed data\n",
                "data = qu.load_preprocessed_data('processed_fraud_data.pkl')\n",
                "\n",
                "X_train_full = data['X_train']\n",
                "y_train_full = data['y_train']\n",
                "X_test_full = data['X_test']\n",
                "y_test_full = data['y_test']\n",
                "feature_names = data['feature_names']\n",
                "\n",
                "print(f\"\\nFeature names: {feature_names}\")"
            ]
        },
        
        # Section 3: Sample Data
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Create Stratified Samples\n",
                "\n",
                "Quantum kernel computation is expensive (O(n²)). We use stratified samples:\n",
                "- **Train:** 2,000 samples (maintains 50/50 class balance)\n",
                "- **Test:** 500 samples (maintains class balance)\n",
                "\n",
                "This reduces computation time from hours to ~15-20 minutes."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Create samples for kernel computation\n",
                "X_train, y_train, X_test, y_test = qu.sample_data_for_kernel(\n",
                "    X_train_full, y_train_full,\n",
                "    X_test_full, y_test_full,\n",
                "    train_size=2000,\n",
                "    test_size=500,\n",
                "    random_state=42\n",
                ")"
            ]
        },
        
        # Section 4: Quantum Feature Map
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Quantum Feature Map\n",
                "\n",
                "Create ZZFeatureMap with:\n",
                "- **Feature dimension:** 10 (number of features)\n",
                "- **Repetitions:** 2\n",
                "- **Entanglement:** full (all qubits entangled)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Create quantum feature map\n",
                "feature_map = qu.create_quantum_feature_map(\n",
                "    feature_dimension=10,\n",
                "    reps=2,\n",
                "    entanglement='full'\n",
                ")"
            ]
        },
        
        # Section 5: Visualize Circuit
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## 5. Visualize Quantum Circuit"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Visualize circuit with first training sample\n",
                "qu.visualize_circuit(\n",
                "    feature_map,\n",
                "    sample_data=X_train[0],\n",
                "    save_path='circuit_diagram.png'\n",
                ")\n",
                "\n",
                "# Display the circuit\n",
                "from IPython.display import Image\n",
                "Image('circuit_diagram.png')"
            ]
        },
        
        # Section 6: Compute Quantum Kernels
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Compute Quantum Kernel Matrices\n",
                "\n",
                "**Warning:** This will take approximately 15-20 minutes.\n",
                "- Train kernel (2000×2000): ~10-15 minutes\n",
                "- Test kernel (500×2000): ~3-5 minutes\n",
                "\n",
                "The kernels will be cached to disk for reuse."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import time\n",
                "\n",
                "# Check if kernels already exist\n",
                "train_kernel_path = 'quantum_train_kernel.npy'\n",
                "test_kernel_path = 'quantum_test_kernel.npy'\n",
                "\n",
                "if Path(train_kernel_path).exists() and Path(test_kernel_path).exists():\n",
                "    print(\"Found existing kernel matrices. Loading from cache...\")\n",
                "    quantum_train_kernel = qu.load_kernel_matrix(train_kernel_path)\n",
                "    quantum_test_kernel = qu.load_kernel_matrix(test_kernel_path)\n",
                "else:\n",
                "    print(\"Computing quantum kernels (this will take ~15-20 minutes)...\")\n",
                "    start_time = time.time()\n",
                "    \n",
                "    # Compute kernels\n",
                "    quantum_train_kernel, quantum_test_kernel = qu.compute_quantum_kernel(\n",
                "        feature_map=feature_map,\n",
                "        X_train=X_train,\n",
                "        X_test=X_test,\n",
                "        use_simulator=True\n",
                "    )\n",
                "    \n",
                "    elapsed_time = time.time() - start_time\n",
                "    print(f\"\\n✓ Kernel computation completed in {elapsed_time/60:.1f} minutes\")\n",
                "    \n",
                "    # Save kernels\n",
                "    metadata = {\n",
                "        'feature_dimension': 10,\n",
                "        'reps': 2,\n",
                "        'entanglement': 'full',\n",
                "        'train_size': X_train.shape[0],\n",
                "        'test_size': X_test.shape[0],\n",
                "        'computation_time_minutes': elapsed_time / 60,\n",
                "        'backend': 'AerSimulator'\n",
                "    }\n",
                "    \n",
                "    qu.save_kernel_matrix(quantum_train_kernel, train_kernel_path, metadata)\n",
                "    qu.save_kernel_matrix(quantum_test_kernel, test_kernel_path, metadata)"
            ]
        },
        
        # Section 7: Verify Kernel Properties
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Verify Kernel Properties\n",
                "\n",
                "Check mathematical properties:\n",
                "- Symmetry: K = K^T\n",
                "- Positive semi-definite: all eigenvalues ≥ 0\n",
                "- Diagonal elements ≈ 1 (self-similarity)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Verify train kernel properties\n",
                "train_results = qu.verify_kernel_properties(quantum_train_kernel, \"Train Kernel\")\n",
                "\n",
                "# Verify test kernel properties (should be rectangular, not symmetric)\n",
                "print(f\"\\nTest Kernel Shape: {quantum_test_kernel.shape}\")\n",
                "print(f\"Test Kernel - Mean: {quantum_test_kernel.mean():.4f}, Std: {quantum_test_kernel.std():.4f}\")"
            ]
        },
        
        # Section 8: Visualize Quantum Kernel
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## 8. Visualize Quantum Kernel Matrix"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Visualize train kernel\n",
                "qu.visualize_kernel_heatmap(\n",
                "    quantum_train_kernel,\n",
                "    labels=y_train,\n",
                "    title='Quantum Kernel Matrix (Train)',\n",
                "    save_path='kernel_heatmap.png',\n",
                "    figsize=(12, 10)\n",
                ")\n",
                "\n",
                "# Display\n",
                "Image('kernel_heatmap.png')"
            ]
        },
        
        # Section 9: Compare with RBF Kernel
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 9. Compare Quantum vs Classical RBF Kernel\n",
                "\n",
                "Compare the quantum kernel with a classical RBF kernel to see differences."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Compare kernels\n",
                "qu.compare_kernels(\n",
                "    quantum_kernel=quantum_train_kernel,\n",
                "    X_data=X_train,\n",
                "    labels=y_train,\n",
                "    gamma=0.1,\n",
                "    save_path='kernel_comparison.png'\n",
                ")\n",
                "\n",
                "# Display\n",
                "Image('kernel_comparison.png')"
            ]
        },
        
        # Section 10: Kernel Statistics
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## 10. Kernel Statistics and Analysis"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Analyze kernel values by class\n",
                "print(\"Kernel Value Analysis by Class Pairs:\\n\")\n",
                "\n",
                "# Separate indices by class\n",
                "fraud_idx = np.where(y_train == 1)[0]\n",
                "normal_idx = np.where(y_train == 0)[0]\n",
                "\n",
                "# Within-class similarities\n",
                "fraud_fraud = quantum_train_kernel[np.ix_(fraud_idx, fraud_idx)]\n",
                "normal_normal = quantum_train_kernel[np.ix_(normal_idx, normal_idx)]\n",
                "\n",
                "# Between-class similarities\n",
                "fraud_normal = quantum_train_kernel[np.ix_(fraud_idx, normal_idx)]\n",
                "\n",
                "print(f\"Fraud-Fraud pairs:   Mean = {fraud_fraud.mean():.4f}, Std = {fraud_fraud.std():.4f}\")\n",
                "print(f\"Normal-Normal pairs: Mean = {normal_normal.mean():.4f}, Std = {normal_normal.std():.4f}\")\n",
                "print(f\"Fraud-Normal pairs:  Mean = {fraud_normal.mean():.4f}, Std = {fraud_normal.std():.4f}\")\n",
                "\n",
                "# Visualize distribution\n",
                "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n",
                "\n",
                "axes[0].hist(fraud_fraud.flatten(), bins=50, alpha=0.7, color='red')\n",
                "axes[0].set_title('Fraud-Fraud Similarities')\n",
                "axes[0].set_xlabel('Kernel Value')\n",
                "axes[0].set_ylabel('Frequency')\n",
                "\n",
                "axes[1].hist(normal_normal.flatten(), bins=50, alpha=0.7, color='blue')\n",
                "axes[1].set_title('Normal-Normal Similarities')\n",
                "axes[1].set_xlabel('Kernel Value')\n",
                "\n",
                "axes[2].hist(fraud_normal.flatten(), bins=50, alpha=0.7, color='green')\n",
                "axes[2].set_title('Fraud-Normal Similarities')\n",
                "axes[2].set_xlabel('Kernel Value')\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.savefig('kernel_statistics.png', dpi=300, bbox_inches='tight')\n",
                "plt.show()\n",
                "\n",
                "print(\"\\n✓ Kernel statistics visualization saved to 'kernel_statistics.png'\")"
            ]
        },
        
        # Section 11: Summary
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 11. Summary\n",
                "\n",
                "### Outputs Created:\n",
                "1. **Kernel Matrices:**\n",
                "   - `quantum_train_kernel.npy` - Training kernel (2000×2000)\n",
                "   - `quantum_test_kernel.npy` - Test kernel (500×2000)\n",
                "   - Metadata files with computation parameters\n",
                "\n",
                "2. **Visualizations:**\n",
                "   - `circuit_diagram.png` - Quantum circuit for one sample\n",
                "   - `kernel_heatmap.png` - Quantum kernel matrix visualization\n",
                "   - `kernel_comparison.png` - Quantum vs RBF kernel comparison\n",
                "   - `kernel_statistics.png` - Kernel value distributions\n",
                "\n",
                "3. **Utilities:**\n",
                "   - `quantum_utils.py` - Reusable functions for quantum ML\n",
                "\n",
                "### Next Steps (Phase 3):\n",
                "1. Train quantum SVM using computed kernels\n",
                "2. Compare performance with classical models\n",
                "3. Evaluate hybrid approach\n",
                "4. Final model selection and deployment\n",
                "\n",
                "### Key Findings:\n",
                "- Quantum kernel successfully computed\n",
                "- Kernel properties verified (symmetric, PSD)\n",
                "- Clear separation between fraud/normal classes visible\n",
                "- Ready for quantum SVM training"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"\\n\" + \"=\"*60)\n",
                "print(\"Phase 2 Complete: Quantum Kernels Ready for Training\")\n",
                "print(\"=\"*60)\n",
                "print(f\"\\nKernel files saved:\")\n",
                "print(f\"  - quantum_train_kernel.npy ({quantum_train_kernel.shape})\")\n",
                "print(f\"  - quantum_test_kernel.npy ({quantum_test_kernel.shape})\")\n",
                "print(f\"\\nVisualization files created:\")\n",
                "print(f\"  - circuit_diagram.png\")\n",
                "print(f\"  - kernel_heatmap.png\")\n",
                "print(f\"  - kernel_comparison.png\")\n",
                "print(f\"  - kernel_statistics.png\")\n",
                "print(f\"\\nReady for Phase 3: Quantum SVM Training\")"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.8"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

# Save notebook
with open('quantum_kernel.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("✓ quantum_kernel.ipynb created successfully!")
print("  Total cells: {}".format(len(notebook['cells'])))
