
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

from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata

if all(col in df_plot.columns for col in ["study_hours_per_day", "sleep_hours", "exam_score"]):
    x = df_plot["study_hours_per_day"]
    y = df_plot["sleep_hours"]
    z = df_plot["exam_score"]

    # Create a smooth grid
    xi = np.linspace(x.min(), x.max(), 50)
    yi = np.linspace(y.min(), y.max(), 50)
    xi, yi = np.meshgrid(xi, yi)

    # Interpolate exam_score over grid
    zi = griddata((x, y), z, (xi, yi), method='cubic')

    # Plot 3D surface
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(xi, yi, zi, cmap="viridis", edgecolor='none', alpha=0.8)
    ax.set_xlabel("Study Hours per Day")
    ax.set_ylabel("Sleep Hours")
    ax.set_zlabel("Exam Score")
    ax.set_title("3D Surface Plot: Study Hours, Sleep, and Exam Score")
    fig.colorbar(surf, shrink=0.5, aspect=10)
    plt.tight_layout()
    plt.show()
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

# ----------------------------
# Step 5: Model Evaluation
# ----------------------------
# Confusion Matrices
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred_dt), annot=True, fmt="d", cmap="Blues")
plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()
plt.show()

plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred_lr), annot=True, fmt="d", cmap="Greens")
plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.show()

# ROC & AUC
plt.figure(figsize=(7,6))
models = [("Decision Tree", dt), ("Logistic Regression", lr)]
for name, model in models:
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        # fallback: decision function or preds
        try:
            y_prob = model.decision_function(X_test)
            y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min())
        except Exception:
            y_prob = model.predict(X_test)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.title("ROC Curves")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# Step 6: Explainability (SHAP & LIME) - optional if packages installed
# ---------------------------------------------------------------------
if shap is not None:
    try:
        explainer = shap.TreeExplainer(dt)
        shap_values = explainer.shap_values(X_test)
        # shap.summary_plot works in notebooks; here we try a bar summary plot
        shap.summary_plot(shap_values, X_test, plot_type="bar")
    except Exception as e:
        print("SHAP plotting failed:", e)
else:
    print("SHAP not available (install shap to run SHAP explainability).")

if lime is not None:
    try:
        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(X_train),
            feature_names=X_train.columns.tolist(),
            class_names=["Low Score", "High Score"],
            mode="classification",
        )
        i = min(5, X_test.shape[0] - 1)
        exp = lime_explainer.explain_instance(X_test.iloc[i].values, dt.predict_proba, num_features=6)
        print("\nLIME explanation for test instance index", i)
        print(exp.as_list())
    except Exception as e:
        print("LIME explanation failed:", e)
else:
    print("LIME not available (install lime to run local explanations).")

# ----------------------------
# Step 7: Save Results
# ----------------------------
print("\nProject Completed - Cleaned dataset saved as students_clean.csv and models trained.")