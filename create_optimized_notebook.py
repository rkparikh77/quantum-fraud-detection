"""
Optimized quantum kernel notebook with smaller default samples
"""
import json

# Load existing notebook
with open('quantum_kernel.ipynb', 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Find and update the sampling cell (Cell index ~7-8)
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code' and any('sample_data_for_kernel' in line for line in cell.get('source', [])):
        # Update to use smaller samples
        cell['source'] = [
            "# Create samples for kernel computation\n",
            "# OPTIMIZED: Using smaller samples for faster computation\n",
            "# Original: train_size=2000, test_size=500 (~40 minutes)\n",
            "# Optimized: train_size=500, test_size=100 (~5 minutes)\n",
            "\n",
            "X_train, y_train, X_test, y_test = qu.sample_data_for_kernel(\n",
            "    X_train_full, y_train_full,\n",
            "    X_test_full, y_test_full,\n",
            "    train_size=500,  # Reduced from 2000 for faster computation\n",
            "    test_size=100,   # Reduced from 500\n",
            "    random_state=42\n",
            ")\n",
            "\n",
            "print(f\"\\nNote: Using smaller samples for practical computation time.\")\n",
            "print(f\"      Increase train_size/test_size if you have more time/resources.\")"
        ]
        print(f"✓ Updated sampling cell (index {i}) to use smaller samples")
        break

# Save optimized notebook
with open('quantum_kernel_optimized.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("✓ Created quantum_kernel_optimized.ipynb")
print("  - train_size: 500 (was 2000)")
print("  - test_size: 100 (was 500)")
print("  - Expected time: ~5 minutes (was ~40 minutes)")
