import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Column names for Seeds dataset
columns = [
    "Area",
    "Perimeter",
    "Compactness",
    "Kernel_Length",
    "Kernel_Width",
    "Asymmetry_Coefficient",
    "Kernel_Groove_Length",
    "Variety"
]

# Load dataset
df = pd.read_csv(
    "seeds.csv",
    sep=r"\s+",
    header=None,
    names=columns,
    engine="python"
)

print("Original dataset shape:", df.shape)

# 1. Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Since there are no missing values, no imputation is required.

# 2. Duplicate rows
duplicate_count = df.duplicated().sum()
print("\nDuplicate rows:", duplicate_count)

df = df.drop_duplicates()
print("Shape after removing duplicates:", df.shape)

# 3. Outlier checking using IQR method
feature_columns = columns[:-1]

print("\nOutlier count by feature:")
for col in feature_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    print(f"{col}: {len(outliers)}")

# We keep the outliers because the dataset is small
# and these values may represent real seed measurements.

# 4. Correlation checking
correlation_matrix = df[feature_columns].corr()

print("\nHighly correlated feature pairs:")
for i in range(len(feature_columns)):
    for j in range(i + 1, len(feature_columns)):
        corr_value = correlation_matrix.iloc[i, j]
        if abs(corr_value) > 0.90:
            print(
                feature_columns[i],
                "-",
                feature_columns[j],
                ":",
                round(corr_value, 3)
            )

# We do not remove correlated features because the assignment requires 7-12 features,
# and all 7 features are meaningful measurements of wheat seeds.

# 5. Normalization
X = df[feature_columns]
y = df["Variety"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

df_scaled = pd.DataFrame(X_scaled, columns=feature_columns)
df_scaled["Variety"] = y.values

print("\nNormalized dataset:")
print(df_scaled.head())

# Save cleaned and normalized dataset
df_scaled.to_csv("cleaned_seeds.csv", index=False)

print("\nCleaned dataset saved as cleaned_seeds.csv")