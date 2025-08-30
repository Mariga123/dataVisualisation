# 📊 Assignment: Data Analysis & Visualization with Pandas and Matplotlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Task 1: Load and Explore Dataset
# -------------------------------

try:
    df = sns.load_dataset("iris")  
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")
    print("Dataset Info:")
    print(df.info(), "\n")
    print("Missing values in dataset:")
    print(df.isnull().sum(), "\n")
    df = df.dropna()   
except FileNotFoundError:
    print("Error: The dataset file was not found. Please check the file path.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")

# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------

print("\nBasic Statistics of Numerical Columns:")
print(df.describe(), "\n")

grouped = df.groupby("species").mean(numeric_only=True)
print("Mean of numerical features grouped by species:")
print(grouped, "\n")

print("Observations:")
print("- Each iris species has distinct average petal and sepal sizes.")
print("- Versicolor tends to have medium-sized petals and sepals.")
print("- Virginica generally has the largest petal and sepal measurements.\n")

# -------------------------------
# Task 3: Data Visualization
# -------------------------------

sns.set(style="whitegrid")

# 1. Line Chart (cumulative petal length)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["petal_length"].cumsum(), label="Cumulative Petal Length")
plt.title("Line Chart: Cumulative Petal Length")
plt.xlabel("Index")
plt.ylabel("Cumulative Petal Length")
plt.legend()
plt.savefig("line_chart.png")
plt.close()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal_length", data=df, estimator="mean", errorbar=None)
plt.title("Bar Chart: Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.savefig("bar_chart.png")
plt.close()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(8,5))
plt.hist(df["sepal_length"], bins=15, edgecolor="black")
plt.title("Histogram: Sepal Length Distribution")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")
plt.savefig("histogram.png")
plt.close()

# 4. Scatter Plot (relationship between sepal length & petal length)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.legend(title="Species")
plt.savefig("scatter_plot.png")
plt.close()

# -------------------------------
# Findings & Observations
# -------------------------------
print("Findings:")
print("1. The dataset is clean with no missing values.")
print("2. Clear differences exist among species in petal and sepal sizes.")
print("3. Histogram shows sepal length is normally distributed around 5–6 cm.")
print("4. Scatter plot shows strong correlation between sepal and petal length across species.")
