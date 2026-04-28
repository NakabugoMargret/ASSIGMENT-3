# Wine Quality Prediction - Group 4

## Setup Instructions for Windows

### Step 1: Install Python
- Download Python from: https://www.python.org/downloads/
- **Important:** Check the box "Add Python to PATH" during installation
- Make sure you have **Python 3.8 or higher**

### Step 2: Open Command Prompt in This Folder
- Right-click anywhere in the `group4_wine_analysis` folder
- Select "Open in Terminal" (or "Open Command Prompt here")
- Or use: `Shift + Right-click` → "Open PowerShell window here"

### Step 3: Install Required Packages
Copy and paste this command into the terminal:
```
pip install -r requirements.txt
```

This will automatically install:
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

### Step 4: Run the Analysis
Copy and paste this command:
```
python harriet.py
```

The dataset is already included - no downloads needed!

### Step 5: View Results
After the script finishes, check the `group4_output` folder for:
- 5 PNG visualizations
- results.txt (full analysis report)

---

## Expected Output
```
✓ All outputs saved to 'group4_output' folder
```

## File Structure
```
group4_wine_analysis/
├── harriet.py                 (Main analysis script)
├── requirements.txt           (Python dependencies)
├── README.md                  (This file)
├── download_dataset.py        (Dataset downloader - optional)
├── winequality-red.csv        (Wine quality dataset - INCLUDED!)
└── group4_output/             (Created after running - contains outputs)
    ├── 01_quality_distribution.png
    ├── 02_alcohol_vs_quality.png
    ├── 03_acidity_vs_quality.png
    ├── 04_correlation_matrix.png
    ├── 05_residual_plots.png
    └── results.txt
```

---

## Troubleshooting

### Error: "'python' is not recognized as an internal or external command"
**Solution 1:** Try `py harriet.py` instead of `python harriet.py`

**Solution 2:** Reinstall Python and make sure "Add Python to PATH" is checked

### Error: "ModuleNotFoundError: No module named 'pandas'"
**Solution:** Make sure you ran `pip install -r requirements.txt` successfully

Try installing manually:
```
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Command Prompt Tips
- To navigate to the folder: `cd C:\path\to\group4_wine_analysis`
- To list files: `dir`
- Copy commands and right-click to paste in Command Prompt

---

## Quick Start (Windows Users)

1. Extract the folder
2. Right-click inside → "Open in Terminal"
3. Paste: `pip install -r requirements.txt`
4. Paste: `python harriet.py`
5. Done! Check `group4_output` for results

---

## Code Summary
This is a **regression analysis** project that:
1. Loads wine quality data (1,143 samples)
2. Performs exploratory data analysis (EDA)
3. Engineers new features
4. Trains 2 regression models (Linear Regression & Decision Tree)
5. Evaluates performance with metrics (RMSE, MAE, R²)
6. Generates visualizations and saves results

---

## Need Help?
Check the `group4_output/results.txt` file for the complete analysis report.
