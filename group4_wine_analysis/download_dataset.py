import kagglehub
import shutil
import os

# Download latest version
path = kagglehub.dataset_download("yasserh/wine-quality-dataset")
print("Path to dataset files:", path)

# Find and copy wine quality CSV to current folder
for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith(".csv"):
            source = os.path.join(root, file)
            destination = "winequality-red.csv"
            shutil.copy(source, destination)
            print(f"✓ Successfully copied {file} as winequality-red.csv")
            print(f"✓ Dataset ready in current folder!")
            exit(0)

print("ERROR: No CSV file found in downloaded dataset")
