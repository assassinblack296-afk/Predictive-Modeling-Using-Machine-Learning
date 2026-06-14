import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Evaluation Metrics
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

# ==========================================
# STEP 1: LOAD AND CLEAN YOUR DATA FILE
# ==========================================
# We use a raw string (r"...") to handle Windows backslashes properly
file_path = r"C:\Users\assas\Downloads\my_fil.csv"
df = pd.read_csv(file_path)

# A helper function to remove '$', commas, and footnotes from text values
def clean_currency_to_numeric(val):
    if pd.isna(val):
        return 0
    val = str(val)
    # Keep only digits using regular expressions
    cleaned = re.sub(r'[^\d]', '', val)
    return float(cleaned) if cleaned else 0

# Select columns safely by their position (Index numbers) to avoid invisible string character errors
# Index 3: 'Actual gross', Index 4: 'Adjusted gross', Index 9: 'Average gross'
df['Actual_gross_clean'] = df.iloc[:, 3].apply(clean_currency_to_numeric)
df['Adjusted_gross_clean'] = df.iloc[:, 4].apply(clean_currency_to_numeric)
df['Average_gross_clean'] = df.iloc[:, 9].apply(clean_currency_to_numeric)

# ==========================================
# STEP 2: CREATE TARGET VARIABLES & SPLIT DATA
# ==========================================
# Define 'High_Grossing' (1) if it's above the median adjusted gross, else (0)
median_gross = df['Adjusted_gross_clean'].median()
df['High_Grossing'] = (df['Adjusted_gross_clean'] > median_gross).astype(int)

# Index 8 is 'Shows'
X = np.column_stack((df.iloc[:, 8].values, df['Average_gross_clean'].values))
y = df['High_Grossing'].values

# Split data: 70% for Training, 30% for Testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Normalize the features so different magnitudes don't distort training
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================
# STEP 3: INITIALIZE AND TRAIN ALGORITHMS
# ==========================================
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=10, random_state=42)
}

trained_models = {}
print("--- MODEL ACCURACY SCORES ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    
    # Predict and assess accuracy
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"{name}: {accuracy * 100:.1f}%")

# ==========================================
# STEP 4: VISUALIZE WITH CONFUSION MATRIX
# ==========================================
# Building a confusion matrix for the Random Forest model
rf_model = trained_models["Random Forest"]
rf_predictions = rf_model.predict(X_test)
cm = confusion_matrix(y_test, rf_predictions)

plt.figure(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Mid/Low Gross", "High Gross"]).plot(cmap='Blues', ax=plt.gca())
plt.title("Confusion Matrix - Random Forest")
plt.tight_layout()
plt.savefig("confusion_matrix_output.png")
print("\n[Saved] Confusion matrix plot saved as 'confusion_matrix_output.png'")

# ==========================================
# STEP 5: VISUALIZE PERFORMANCE WITH ROC CURVES
# ==========================================
plt.figure(figsize=(7, 5))

for name, model in trained_models.items():
    # Extract the probabilities for the positive class (High Grossing)
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

# Plot the diagonal baseline representing a random guess
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("roc_curve_output.png")
print("[Saved] ROC Curve plot saved as 'roc_curve_output.png'")