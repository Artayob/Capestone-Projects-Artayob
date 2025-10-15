import pandas as pd
from pandas.plotting import parallel_coordinates
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)
import warnings
warnings.filterwarnings("ignore")

try:
    import shap
except Exception:
    shap = None
try:
    import lime
    import lime.lime_tabular
except Exception:
    lime = None

#load dataset
df = pd.read_csv("student_habits_performance (1).csv", sep=";")

# Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)

print("Columns:", df.columns.tolist())
print("Dataset Shape:", df.shape)
print("\nInitial dtypes:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nSummary Stats:\n", df.describe(include="all"))


# Make a copy with original (string) categoricals for nicer plots
df_plot = df.copy()
# ----------------------------
# Step 3: Exploratory Data Analysis (EDA)
# ----------------------------

# For plotting, prefer df_plot (original readable categories) but ensure numeric target exists there too
df_plot["exam_score"] = pd.to_numeric(df_plot["exam_score"], errors="coerce")
df_plot["exam_score"].fillna(df["exam_score"].median(), inplace=True)

# 2D Visualisations
plt.figure(figsize=(6,4))
sns.scatterplot(
    x=df_plot.get("study_hours_per_day", df.get("study_hours_per_day")),
    y="exam_score",
    data=df_plot
)
plt.title("Study Hours vs Exam Score")
plt.tight_layout()
plt.show()

# boxplot by gender if available
if "gender" in df_plot.columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(x="gender", y="exam_score", data=df_plot)
    plt.title("Exam Score Distribution by Gender (original labels)")
    plt.tight_layout()
    plt.show()

# violinplot by diet_quality if available
if "diet_quality" in df_plot.columns:
    plt.figure(figsize=(6,4))
    sns.violinplot(x="diet_quality", y="exam_score", data=df_plot)
    plt.title("Exam Score by Diet Quality (original labels)")
    plt.tight_layout()
    plt.show()

# Correlation heatmap (use numeric columns from df)
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap (cleaned & encoded)")
plt.tight_layout()
plt.show()

# 3D Plot (plotly) — will show categorical numeric color if gender encoded; use plot copy for nicer legend if possible
if "study_hours_per_day" in df_plot.columns and "sleep_hours" in df_plot.columns:
    color_col = "gender" if "gender" in df_plot.columns else None
    fig = px.scatter_3d(
        df_plot,
        x="study_hours_per_day",
        y="sleep_hours",
        z="exam_score",
        color=color_col,
        title="3D Scatter: Study Hours, Sleep, Exam Score"
    )
    fig.show()

# Ensure exam_score is numeric
df_plot["exam_score"] = pd.to_numeric(df_plot["exam_score"], errors="coerce")
df_plot["exam_score"].fillna(df["exam_score"].median(), inplace=True)

# ======================
# 2D Scatter Plot
# ======================
plt.figure(figsize=(6, 4))
sns.scatterplot(
    x=df_plot.get("study_hours_per_day", df.get("study_hours_per_day")),
    y="exam_score",
    data=df_plot
)
plt.title("Study Hours vs Exam Score")
plt.tight_layout()
plt.show()

# ======================
# 1. Stacked Bar Chart
# ======================
if "gender" in df_plot.columns and "diet_quality" in df_plot.columns:
    plt.figure(figsize=(8, 5))
    stacked_data = df_plot.groupby(["gender", "diet_quality"]).size().unstack(fill_value=0)
    stacked_data.plot(kind="bar", stacked=True, colormap="viridis", figsize=(8, 5))
    plt.title("Stacked Bar Chart: Gender vs Diet Quality")
    plt.xlabel("Gender")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

# ======================
# 2. Parallel Coordinates Plot
# ======================
numeric_cols = df_plot.select_dtypes(include=["float64", "int64"]).columns.tolist()
if "gender" in df_plot.columns:
    # Use gender as class column for color coding
    df_parallel = df_plot[numeric_cols + ["gender"]].dropna()
    plt.figure(figsize=(10, 6))
    parallel_coordinates(df_parallel, class_column="gender", colormap=plt.cm.Set2)
    plt.title("Parallel Coordinates Plot (Colored by Gender)")
    plt.tight_layout()
    plt.show()

# ======================
# 3. Radar (Spider) Plot
# ======================
# Example: mean exam_score by diet_quality (or gender if not available)
category_col = "diet_quality" if "diet_quality" in df_plot.columns else "gender"
if category_col in df_plot.columns:
    radar_data = df_plot.groupby(category_col)[["study_hours_per_day", "sleep_hours", "exam_score"]].mean().reset_index()

    # Radar setup
    categories = list(radar_data.columns[1:])
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # Close the circle

    plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)

    for i, row in radar_data.iterrows():
        values = row[categories].tolist()
        values += values[:1]
        ax.plot(angles, values, label=row[category_col])
        ax.fill(angles, values, alpha=0.25)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    plt.title(f"Radar Plot: Mean Study, Sleep & Exam Score by {category_col.capitalize()}")
    plt.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    plt.tight_layout()
    plt.show()

# ======================
# Boxplot by Gender
# ======================
if "gender" in df_plot.columns:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="gender", y="exam_score", data=df_plot)
    plt.title("Exam Score Distribution by Gender (original labels)")
    plt.tight_layout()
    plt.show()

# ======================
# Violinplot by Diet Quality
# ======================
if "diet_quality" in df_plot.columns:
    plt.figure(figsize=(6, 4))
    sns.violinplot(x="diet_quality", y="exam_score", data=df_plot)
    plt.title("Exam Score by Diet Quality (original labels)")
    plt.tight_layout()
    plt.show()

# ======================
# Correlation Heatmap
# ======================
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap (cleaned & encoded)")
plt.tight_layout()
plt.show()

# ======================
# 3D Scatter Plot
# ======================
if "study_hours_per_day" in df_plot.columns and "sleep_hours" in df_plot.columns:
    color_col = "gender" if "gender" in df_plot.columns else None
    fig = px.scatter_3d(
        df_plot,
        x="study_hours_per_day",
        y="sleep_hours",
        z="exam_score",
        color=color_col,
        title="3D Scatter: Study Hours, Sleep, Exam Score"
    )
    fig.show()