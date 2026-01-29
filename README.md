# Quantum-Classical ML for Fraud Detection

## Phase 1: Classical Baseline Models

This project implements a hybrid quantum-classical machine learning system for credit card fraud detection. Phase 1 establishes classical baseline models for comparison with future quantum implementations.

## Project Structure

```
quantum-fraud-detection/
├── classical_baseline.ipynb    # Main Jupyter notebook
├── requirements.txt             # Python dependencies
├── processed_fraud_data.pkl     # Preprocessed dataset (generated)
├── classical_svm.pkl            # Trained SVM model (generated)
├── rf.pkl                       # Trained Random Forest model (generated)
├── xgb.pkl                      # Trained XGBoost model (generated)
└── baseline_metrics.json        # Model performance metrics (generated)
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

The project uses the **Kaggle Credit Card Fraud Detection** dataset.

**Option A: Using Kaggle API (Recommended)**

```bash
# Install Kaggle CLI
pip install kaggle

# Configure Kaggle credentials (place kaggle.json in ~/.kaggle/)
# Download from: https://www.kaggle.com/settings/account

# Download dataset
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip
```

**Option B: Manual Download**

1. Visit: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Download `creditcard.csv`
3. Place it in the project directory

### 3. Run the Notebook

```bash
jupyter notebook classical_baseline.ipynb
```

Or use JupyterLab:

```bash
jupyter lab classical_baseline.ipynb
```

## What Phase 1 Does

### Data Preprocessing
- ✅ Handles severe class imbalance using SMOTE
- ✅ Normalizes features to [0, 1] range
- ✅ Selects top 10 most important features using Random Forest
- ✅ Creates 80/20 train/test split with stratification

### Classical Models
- ✅ **RBF Kernel SVM** - Support Vector Machine with radial basis function
- ✅ **Random Forest** - Ensemble of 200 decision trees
- ✅ **XGBoost** - Gradient boosting classifier

### Evaluation Metrics
- ✅ Accuracy
- ✅ Precision, Recall, F1-Score
- ✅ ROC-AUC Score
- ✅ Confusion Matrix Visualizations
- ✅ ROC Curve Comparisons

## Expected Outputs

After running the notebook, you'll have:

1. **processed_fraud_data.pkl** - Preprocessed and balanced dataset
2. **classical_svm.pkl** - Trained SVM model
3. **rf.pkl** - Trained Random Forest model
4. **xgb.pkl** - Trained XGBoost model
5. **baseline_metrics.json** - Performance metrics for all models

## Dataset Information

- **Source**: Kaggle Credit Card Fraud Detection
- **Size**: 284,807 transactions
- **Features**: 30 (28 PCA-transformed + Time + Amount)
- **Classes**: Normal (0) and Fraud (1)
- **Imbalance**: ~0.17% fraudulent transactions

## Key Features

### Visualizations
- Class distribution (before/after SMOTE)
- Feature importance rankings
- Confusion matrices for all models
- ROC curves with AUC scores
- Performance comparison charts

### Model Persistence
All trained models and preprocessed data are saved for:
- Future quantum-classical hybrid implementations
- Quick model loading and inference
- Reproducible results

## Next Steps (Future Phases)

- **Phase 2**: Implement quantum feature maps using Qiskit
- **Phase 3**: Build hybrid quantum-classical models
- **Phase 4**: Compare quantum vs classical performance
- **Phase 5**: Optimize quantum circuits for production

## Requirements

- Python 3.8+
- 8GB+ RAM recommended
- GPU optional (speeds up XGBoost training)

## Troubleshooting

### Dataset Not Found
Ensure `creditcard.csv` is in the project directory. Update the path in the notebook if needed:
```python
data_path = 'path/to/creditcard.csv'
```

### Memory Issues
If you encounter memory errors:
- Reduce SMOTE sampling
- Use a subset of the data for initial testing
- Close other applications

### Slow Training
- Enable GPU support for XGBoost
- Reduce `n_estimators` for Random Forest
- Use `n_jobs=-1` to utilize all CPU cores

## License

This project is for educational and research purposes.

## Acknowledgments

- Dataset: ULB Machine Learning Group
- Libraries: Qiskit, scikit-learn, XGBoost, imbalanced-learn
