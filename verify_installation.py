"""
Verify Installation of All Required Packages
This script checks if all dependencies for the quantum-classical fraud detection project are installed correctly.
"""

import sys

def check_package(package_name, import_name=None):
    """Check if a package is installed and importable"""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        print(f"✓ {package_name:30s} - OK")
        return True
    except ImportError as e:
        print(f"✗ {package_name:30s} - FAILED: {e}")
        return False

def main():
    print("="*70)
    print("VERIFYING INSTALLATION FOR QUANTUM-CLASSICAL FRAUD DETECTION")
    print("="*70)
    print()
    
    packages = [
        # Core packages
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("joblib", "joblib"),
        
        # Jupyter
        ("jupyter", "jupyter"),
        ("ipykernel", "IPython.kernel"),
        ("notebook", "notebook"),
        
        # ML Libraries
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("imbalanced-learn", "imblearn"),
        
        # Quantum Libraries
        ("qiskit", "qiskit"),
        ("qiskit-aer", "qiskit_aer"),
        ("qiskit-machine-learning", "qiskit_machine_learning"),
        
        # Utilities
        ("kaggle", "kaggle"),
    ]
    
    print("Checking packages...")
    print("-" * 70)
    
    results = []
    for package_name, import_name in packages:
        results.append(check_package(package_name, import_name))
    
    print("-" * 70)
    print()
    
    # Summary
    total = len(results)
    passed = sum(results)
    failed = total - passed
    
    print("="*70)
    print(f"SUMMARY: {passed}/{total} packages installed successfully")
    print("="*70)
    
    if failed > 0:
        print(f"\n⚠ {failed} package(s) failed to import.")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)
    else:
        print("\n✓ All packages installed successfully!")
        print("\nYou're ready to run the Jupyter notebook:")
        print("  jupyter notebook classical_baseline.ipynb")
        sys.exit(0)

if __name__ == "__main__":
    main()
