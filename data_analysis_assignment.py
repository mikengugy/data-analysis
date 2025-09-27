
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ============================================
# 2. Load and Explore Dataset
# ============================================

try:
    # Load iris dataset from sklearn
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({i: name for i, name in enumerate(iris.target_names)})
    print("✅ Dataset loaded successfully!\n")
except FileNotFoundError:
    print("❌ Dataset file not found.")
except Exception as e:
    print(f"❌ Error: {e}")

print("--- First 5 Rows of Data ---")
print(df.head(), "\n")

print("--- Dataset Info ---")
print(df.info(), "\n")

print("--- Missing Values ---")
print(df.isnull().sum(), "\n")


df = df.dropna()


print("--- Descriptive Statistics ---")
print(df.describe(), "\n")

print("--- Mean values by Species ---")
species_means = df.groupby('species').mean()
print(species_means, "\n")

print("Observations:")
print("1. Setosa generally has the smallest petal dimensions.")
print("2. Virginica has the largest petal and sepal dimensions.")
print("3. Versicolor values lie between Setosa and Virginica.\n")



sns.set(style="whitegrid")

# Line chart - sepal length trend
plt.figure(figsize=(8,5))
plt.plot(df['sepal length (cm)'], label="Sepal Length")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# Bar chart - average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="muted")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# Histogram - distribution of sepal width
plt.figure(figsize=(8,5))
sns.histplot(df['sepal width (cm)'], bins=20, kde=True, color="skyblue")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter plot - sepal length vs petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
