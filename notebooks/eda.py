import pandas as pd

# Load dataset
df = pd.read_csv("data/StressLevelDataset.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nCorrelation Matrix:")
print(df.corr())

print("\nEDA Completed Successfully")