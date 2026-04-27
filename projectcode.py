# =========================
# STUDENT PERFORMANCE PREDICTION PROJECT
# =========================

# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from sklearn.feature_selection import SelectKBest, chi2

# Imbalance handling
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE

# =========================
# STEP 1: LOAD DATA
# =========================

df = pd.read_csv(r"C:\Users\HP\Downloads\student_data.csv")   # CHANGE FILE NAME

print("Dataset Shape:", df.shape)
print(df.head())

# =========================
# STEP 2: DATA PREPROCESSING
# =========================

# Handle missing values
df = df.drop(["student_id", "exam_date"], axis=1)

print("vani")
# Encode categorical data
le = LabelEncoder()
for col in ["exam_type", "subject", "teacher_name", "grade"]:
    df[col] = le.fit_transform(df[col])


# =========================
# STEP 3: DEFINE TARGET
# =========================

# Example: assume final result column is 'performance'
# Change according to your dataset

target_column = "grade"

X = df.drop(target_column, axis=1)
y = df[target_column]
# =========================
# STEP 4: FEATURE SCALING
# =========================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# STEP 5: EDA (Exploratory Data Analysis)
# =========================

# Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# Target distribution
sns.countplot(x=y)
plt.title("Target Distribution")
plt.show()

# =========================
# STEP 6: FEATURE SELECTION
# =========================

selector = SelectKBest(score_func=chi2, k=5)
X_new = selector.fit_transform(abs(X_scaled), y)

print("Selected Features Shape:", X_new.shape)

# =========================
# STEP 7: TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X_new, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# FUNCTION: EVALUATION
# =========================

def evaluate_model(name, y_test, y_pred):
    print("\n======================")
    print(name)
    print("======================")
    
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(name)
    plt.show()

# =========================
# STEP 8: BASELINE MODEL
# =========================

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

evaluate_model("Baseline Model", y_test, y_pred)

print("\n")
print("Predicting pass and fail")
print(y_pred)

pass_fail=[]

for g in y_pred:
    if g>=5:
        pass_fail.append("pass")
    else:
        pass_fail.append("Fail")
print(pass_fail)
# =========================
# STEP 9: HANDLE IMBALANCE
# =========================

# ---- SMOTE ----
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_train, y_train)

model_smote = LogisticRegression(max_iter=1000)
model_smote.fit(X_smote, y_smote)

y_pred_smote = model_smote.predict(X_test)

evaluate_model("SMOTE Model", y_test, y_pred_smote)

# ---- OVERSAMPLING ----
train_df = pd.DataFrame(X_train)
train_df['target'] = y_train.values

majority = train_df[train_df['target'] == 0]
minority = train_df[train_df['target'] == 1]

minority_upsampled = resample(minority,
                             replace=True,
                             n_samples=len(majority),
                             random_state=42)

df_over = pd.concat([majority, minority_upsampled])

X_over = df_over.drop('target', axis=1)
y_over = df_over['target']

model_over = LogisticRegression(max_iter=1000)
model_over.fit(X_over, y_over)

y_pred_over = model_over.predict(X_test)

evaluate_model("Oversampling Model", y_test, y_pred_over)

# =========================
# STEP 10: FINAL COMPARISON
# =========================

from sklearn.metrics import precision_score, recall_score, f1_score

models = {
    "Baseline": y_pred,
    "SMOTE": y_pred_smote,
    "Oversampling": y_pred_over
}

results = []

for name, pred in models.items():
    results.append({
    "Model": name,
    "Precision": precision_score(y_test, pred, average='macro'),
    "Recall": recall_score(y_test, pred, average='macro'),
    "F1 Score": f1_score(y_test, pred, average='macro')
})

results_df = pd.DataFrame(results)
print("\nFinal Comparison:\n", results_df)

# Plot comparison
results_df.set_index("Model").plot(kind='bar')
plt.title("Model Comparison")
plt.show()
