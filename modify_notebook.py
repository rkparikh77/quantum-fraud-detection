import json
import sys

# Read the notebook
with open('classical_baseline.ipynb', 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Find the SVM training cell (section 5.1)
svm_cell_index = None
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code' and any('Training RBF Kernel SVM' in line for line in cell.get('source', [])):
        svm_cell_index = i
        break

if svm_cell_index is None:
    print("ERROR: Could not find SVM training cell")
    sys.exit(1)

# Create new sampling cell
sampling_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Create stratified sample for SVM training (RBF kernel is O(n²) - very slow on large datasets)\n",
        "print(\"Creating stratified sample for SVM training...\")\n",
        "print(f\"  Original training size: {X_train_balanced.shape[0]} samples\")\n",
        "\n",
        "# Sample 15,000 samples (stratified to maintain class balance)\n",
        "sample_size = 15000\n",
        "X_train_svm, _, y_train_svm, _ = train_test_split(\n",
        "    X_train_balanced, y_train_balanced,\n",
        "    train_size=sample_size,\n",
        "    stratify=y_train_balanced,\n",
        "    random_state=42\n",
        ")\n",
        "\n",
        "print(f\"  SVM training sample size: {X_train_svm.shape[0]} samples\")\n",
        "print(f\"  Sample class distribution:\")\n",
        "print(pd.Series(y_train_svm).value_counts())\n",
        "print(f\"\\n  Note: Using smaller sample for SVM to reduce training time from days to minutes.\")\n",
        "print(f\"        Random Forest and XGBoost will use the full dataset.\")"
    ]
}

# Modify the SVM training cell
modified_svm_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "print(\"\\nTraining RBF Kernel SVM on stratified sample...\")\n",
        "print(\"  This should take 5-10 minutes...\")\n",
        "\n",
        "svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)\n",
        "svm_model.fit(X_train_svm, y_train_svm)\n",
        "\n",
        "# Predictions on full test set\n",
        "y_pred_svm = svm_model.predict(X_test_scaled)\n",
        "y_pred_svm_proba = svm_model.predict_proba(X_test_scaled)[:, 1]\n",
        "\n",
        "print(\"✓ SVM model trained successfully\")\n",
        "\n",
        "# Save model\n",
        "with open('classical_svm.pkl', 'wb') as f:\n",
        "    pickle.dump(svm_model, f)\n",
        "print(\"✓ SVM model saved to 'classical_svm.pkl'\")"
    ]
}

# Insert sampling cell before SVM training cell
notebook['cells'].insert(svm_cell_index, sampling_cell)

# Replace the SVM training cell (now at index + 1)
notebook['cells'][svm_cell_index + 1] = modified_svm_cell

# Save the modified notebook
with open('classical_baseline.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("✓ Notebook modified successfully!")
print(f"  - Added stratified sampling cell before SVM training")
print(f"  - Modified SVM training to use 15,000 sample instead of 454k")
print(f"  - Backup saved as: classical_baseline_backup.ipynb")
