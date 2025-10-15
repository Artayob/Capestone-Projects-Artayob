
# CAPSTONE PROJECT - STUDENT HABITS & PERFORMANCE 


# Import Libraries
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

# Ensure exam_score exists and is numeric
if "exam_score" not in df.columns:
    raise KeyError(
        "Column 'exam_score' not found. Check your CSV for exact column name (case/spacing)."
    )

# Convert exam_score to numeric if needed (coerce -> NaN for bad strings)
df["exam_score"] = pd.to_numeric(df["exam_score"], errors="coerce")

#Cleaning & Encoding

# handling missing values 
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# Using the median values to fill the missing values 
for col in num_cols:
    median_val = df[col].median()
    df[col].fillna(median_val, inplace=True)

# 2.2 For categorical columns (object / non-numeric), impute mode
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
for col in cat_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].mode().iloc[0], inplace=True)


df_plot = df_plot.fillna("")  

# Encodng categorical variables
label_encoders = {}
categorical_for_encoding = df.select_dtypes(include=["object"]).columns.tolist()
for col in categorical_for_encoding:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
    if col in df_plot.columns:
        df_plot[col] = df_plot[col].astype(str)  

# Standardizing numeric features
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if "exam_score" in numeric_cols:
    numeric_cols_for_scaling = [c for c in numeric_cols if c != "exam_score"]
else:
    numeric_cols_for_scaling = numeric_cols[:]  

scaler = StandardScaler()
if numeric_cols_for_scaling:
    df[numeric_cols_for_scaling] = scaler.fit_transform(df[numeric_cols_for_scaling])

df.to_csv("students_clean.csv", index=False)
print("\nSaved cleaned dataset -> students_clean.csv")

# ----------------------------
# Step 3: Exploratory Data Analysis (EDA)
# ----------------------------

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

# ----------------------------
# Step 4: Model Development
# ----------------------------
# Prepare X, y
X = df.drop("exam_score", axis=1)
y = (df["exam_score"] >= df["exam_score"].median()).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=2000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

print("\nDecision Tree Report:\n", classification_report(y_test, y_pred_dt))
print("Logistic Regression Report:\n", classification_report(y_test, y_pred_lr))