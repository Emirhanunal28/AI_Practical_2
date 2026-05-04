import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

# Create folder for figures
os.makedirs("figures", exist_ok=True)

# Column names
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

# Load original dataset
df = pd.read_csv(
    "seeds.csv",
    sep=r"\s+",
    header=None,
    names=columns,
    engine="python"
)

feature_columns = columns[:-1]

# 1. Basic statistical indicators
statistics = df[feature_columns].describe()
print("Statistical summary:")
print(statistics)

statistics.to_csv("statistics_summary.csv")

# 2. Class balance
class_counts = df["Variety"].value_counts().sort_index()
print("\nClass distribution:")
print(class_counts)

plt.figure(figsize=(6, 4))
class_counts.plot(kind="bar")
plt.title("Figure 1. Class Distribution")
plt.xlabel("Seed Variety")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.savefig("figures/figure_1_class_distribution.png")
plt.show()

# 3. 2D scatter plot
plt.figure(figsize=(7, 5))
plt.scatter(df["Area"], df["Perimeter"], c=df["Variety"])
plt.title("Figure 2. 2D Scatter Plot: Area vs Perimeter")
plt.xlabel("Area")
plt.ylabel("Perimeter")
plt.tight_layout()
plt.savefig("figures/figure_2_2d_scatter_area_perimeter.png")
plt.show()

# 4. 3D scatter plot
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(
    df["Area"],
    df["Perimeter"],
    df["Kernel_Length"],
    c=df["Variety"]
)
ax.set_title("Figure 3. 3D Scatter Plot")
ax.set_xlabel("Area")
ax.set_ylabel("Perimeter")
ax.set_zlabel("Kernel Length")
plt.tight_layout()
plt.savefig("figures/figure_3_3d_scatter.png")
plt.show()

# 5. Histograms for all features
for i, col in enumerate(feature_columns, start=4):
    plt.figure(figsize=(6, 4))
    plt.hist(df[col], bins=15)
    plt.title(f"Figure {i}. Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"figures/figure_{i}_histogram_{col}.png")
    plt.show()

# 6. Boxplots for key features
key_features = ["Area", "Perimeter", "Kernel_Length", "Kernel_Width"]

for i, col in enumerate(key_features, start=11):
    ax = df.boxplot(column=col, by="Variety", figsize=(6, 4))
    plt.title(f"Figure {i}. Boxplot of {col} by Variety")
    plt.suptitle("")
    plt.xlabel("Variety")
    plt.ylabel(col)
    plt.tight_layout()
    plt.savefig(f"figures/figure_{i}_boxplot_{col}.png")
    plt.show()