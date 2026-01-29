# Download the Kaggle Credit Card Fraud Detection dataset
# Make sure you have kaggle.json configured in ~/.kaggle/

Write-Host "Downloading Kaggle Credit Card Fraud Detection dataset..." -ForegroundColor Cyan
Write-Host ""

# Download dataset
Write-Host "Downloading dataset..." -ForegroundColor Cyan
kaggle datasets download -d mlg-ulb/creditcardfraud

if (Test-Path "creditcardfraud.zip") {
    # Unzip dataset
    Write-Host ""
    Write-Host "Extracting dataset..." -ForegroundColor Cyan
    Expand-Archive -Path "creditcardfraud.zip" -DestinationPath "." -Force
    
    # Clean up zip file
    Remove-Item "creditcardfraud.zip"
    
    Write-Host ""
    Write-Host "Dataset downloaded and extracted successfully!" -ForegroundColor Green
    Write-Host "File: creditcard.csv" -ForegroundColor White
}
else {
    Write-Host ""
    Write-Host "Download failed. Please check your Kaggle API credentials." -ForegroundColor Red
    Write-Host "1. Go to https://www.kaggle.com/settings/account" -ForegroundColor Yellow
    Write-Host "2. Click 'Create New API Token'" -ForegroundColor Yellow
    Write-Host "3. Place kaggle.json in C:\Users\$env:USERNAME\.kaggle\" -ForegroundColor Yellow
}
