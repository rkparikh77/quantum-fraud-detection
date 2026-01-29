# Quantum-Classical Fraud Detection - Quick Start

## ✅ Installation Complete!

All dependencies have been successfully installed. You're ready to start!

## 📋 Installed Packages

### Core Libraries
- ✓ numpy 2.4.1
- ✓ pandas 2.3.3
- ✓ matplotlib 3.10.8
- ✓ seaborn 0.13.2
- ✓ jupyter 1.1.1
- ✓ kaggle 1.8.3

### Machine Learning
- ✓ scikit-learn 1.8.0
- ✓ xgboost 3.1.3
- ✓ imbalanced-learn 0.14.1

### Quantum Computing
- ✓ qiskit 2.3.0
- ✓ qiskit-aer 0.17.2
- ✓ qiskit-machine-learning 0.9.0

## 🎯 Next Steps

### 1. Download the Dataset

**Option A - Automated (PowerShell)**:
```powershell
.\download_dataset.ps1
```

**Option B - Manual (Kaggle CLI)**:
```bash
# First, configure Kaggle API credentials
# Download kaggle.json from: https://www.kaggle.com/settings/account
# Place it in: C:\Users\<YourUsername>\.kaggle\

kaggle datasets download -d mlg-ulb/creditcardfraud
Expand-Archive creditcardfraud.zip -DestinationPath .
```

**Option C - Manual Download**:
1. Visit: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click "Download" button
3. Extract `creditcard.csv` to the project directory

### 2. Launch Jupyter Notebook

```bash
jupyter notebook classical_baseline.ipynb
```

Or use JupyterLab:
```bash
jupyter lab
```

### 3. Run the Analysis

Once the notebook opens:
1. Click "Cell" → "Run All" to execute all cells
2. Or run cells individually with `Shift + Enter`

The notebook will:
- ✅ Load and explore the fraud detection dataset
- ✅ Preprocess data with SMOTE balancing
- ✅ Select top 10 features
- ✅ Train 3 classical models (SVM, Random Forest, XGBoost)
- ✅ Generate comprehensive evaluation metrics
- ✅ Create visualizations
- ✅ Save all models and results

## 📊 Expected Outputs

After running the notebook, you'll have:

| File | Description |
|------|-------------|
| `processed_fraud_data.pkl` | Preprocessed dataset with SMOTE balancing |
| `classical_svm.pkl` | Trained RBF SVM model |
| `rf.pkl` | Trained Random Forest model |
| `xgb.pkl` | Trained XGBoost model |
| `baseline_metrics.json` | Performance metrics (JSON format) |

## 🔧 Troubleshooting

### Dataset Not Found
If you see "Dataset not found" error:
- Ensure `creditcard.csv` is in the project directory
- Update the `data_path` variable in the notebook if needed

### Kaggle API Issues
If Kaggle download fails:
- Check that `kaggle.json` is in `C:\Users\<YourUsername>\.kaggle\`
- Verify your Kaggle account is verified (phone number required)

### Memory Issues
If you run out of memory:
- Close other applications
- Reduce SMOTE sampling in the notebook
- Use a smaller data subset for testing

## 📚 Additional Resources

- **README.md** - Comprehensive project documentation
- **verify_installation.py** - Check package installations
- **requirements.txt** - Full dependency list

## 🎓 What's Next?

After completing Phase 1, you'll be ready for:
- **Phase 2**: Quantum feature encoding
- **Phase 3**: Hybrid quantum-classical models
- **Phase 4**: Performance comparison and analysis

---

**Ready to start? Run the notebook and begin your quantum ML journey! 🚀**
