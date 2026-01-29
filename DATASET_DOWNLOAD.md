# How to Download the Kaggle Credit Card Fraud Detection Dataset

## Option 1: Manual Download (Recommended - Easiest)

1. **Visit the dataset page:**
   - Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

2. **Sign in to Kaggle:**
   - Create a free account if you don't have one
   - Verify your account (phone number required)

3. **Download the dataset:**
   - Click the "Download" button (top right)
   - This will download `creditcardfraud.zip` (about 150 MB)

4. **Extract the file:**
   - Extract `creditcard.csv` from the zip file
   - Move `creditcard.csv` to this project directory:
     ```
     C:\Users\Rahil Parikh\Downloads\Masters Documents\ML_Projects\quantum-fraud-detection\
     ```

5. **Verify:**
   - You should now have `creditcard.csv` in the project folder
   - File size should be approximately 150 MB
   - Contains 284,807 rows and 31 columns

---

## Option 2: Using Kaggle API (Advanced)

### Step 1: Get API Credentials

1. Go to: https://www.kaggle.com/settings/account
2. Scroll to "API" section
3. Click "Create New API Token"
4. This downloads `kaggle.json`

### Step 2: Configure Credentials

Place `kaggle.json` in:
```
C:\Users\Rahil Parikh\.kaggle\kaggle.json
```

Create the directory if it doesn't exist:
```powershell
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.kaggle"
Move-Item kaggle.json "$env:USERPROFILE\.kaggle\kaggle.json"
```

### Step 3: Add Kaggle to PATH

The Kaggle CLI was installed but isn't in your PATH. Add it:

```powershell
# Find where kaggle was installed
pip show kaggle

# It's likely in:
# C:\Users\Rahil Parikh\AppData\Roaming\Python\Python314\Scripts
```

Then run:
```powershell
# Use full path to kaggle
& "C:\Users\Rahil Parikh\AppData\Roaming\Python\Python314\Scripts\kaggle.exe" datasets download -d mlg-ulb/creditcardfraud

# Extract
Expand-Archive -Path "creditcardfraud.zip" -DestinationPath "." -Force
Remove-Item "creditcardfraud.zip"
```

---

## Option 3: Direct Command (If Kaggle is configured)

If you've set up Kaggle API credentials:

```powershell
# Download
python -m kaggle datasets download -d mlg-ulb/creditcardfraud

# Extract
Expand-Archive -Path "creditcardfraud.zip" -DestinationPath "." -Force
Remove-Item "creditcardfraud.zip"
```

---

## Verification

After downloading, verify the file:

```powershell
# Check if file exists
Test-Path creditcard.csv

# Check file size (should be ~150 MB)
(Get-Item creditcard.csv).Length / 1MB
```

---

## Next Steps

Once you have `creditcard.csv` in the project directory:

1. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook classical_baseline.ipynb
   ```

2. **Run the notebook:**
   - Execute all cells with "Cell → Run All"
   - Or run individually with Shift+Enter

---

## Troubleshooting

**"Dataset requires phone verification"**
- Go to Kaggle account settings
- Add and verify your phone number

**"403 Forbidden"**
- Make sure you're signed in to Kaggle
- Accept the dataset's terms of use on the website

**File not found in notebook**
- Ensure `creditcard.csv` is in the same directory as the notebook
- Check the file name (case-sensitive on some systems)

---

**Recommendation:** Use **Option 1 (Manual Download)** - it's the simplest and most reliable method!
