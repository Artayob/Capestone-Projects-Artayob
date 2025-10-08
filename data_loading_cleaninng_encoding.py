
# CAPSTONE PROJECT - STUDENT HABITS & PERFORMANCE 


# Import Libraries
import pandas as pd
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