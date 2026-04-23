import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# NLP and ML tools
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, roc_curve, auc, precision_recall_curve, average_precision_score

# The Machine Learning Models
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

print("Loading dataset...")
os.makedirs("models", exist_ok=True)

# 1. Load the dataset
df = pd.read_csv("data/legal_dataset.csv")

# 2. Split Data (80% for training, 20% for testing)
X_train, X_test, y_train, y_test = train_test_split(df['clause_text'], df['label'], test_size=0.2, random_state=42)

# 3. TF-IDF Vectorization
print("Vectorizing text (TF-IDF)...")
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Choose and Train the Classifier
print("Training Classification Model...")
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
# classifier = LinearSVC(random_state=42)
# classifier = MultinomialNB()

classifier.fit(X_train_vec, y_train)

# 5. Evaluate the Model
y_pred = classifier.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy on unseen test data: {acc * 100:.1f}%")

# ==========================================
# 📈 VISUALIZATIONS FOR TRAINING EVALUATION (NOW 4 GRAPHS!)
# ==========================================
print("Generating evaluation plots...")
sns.set_theme(style="whitegrid")

# Create a 2x2 grid for our 4 graphs
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# --- Graph 1: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0], 
            xticklabels=['Safe (0)', 'Risk (1)'], 
            yticklabels=['Safe (0)', 'Risk (1)'])
axes[0, 0].set_title('1. Confusion Matrix', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Predicted Label')
axes[0, 0].set_ylabel('True Label')

# --- Graph 2: Feature Importance ---
feature_names = np.array(vectorizer.get_feature_names_out())
if hasattr(classifier, 'feature_importances_'):
    importances = classifier.feature_importances_
elif hasattr(classifier, 'coef_'):
    importances = np.abs(classifier.coef_[0])
else:
    importances = np.zeros(len(feature_names)) 

top_indices = np.argsort(importances)[-10:]
top_features = feature_names[top_indices]
top_importances = importances[top_indices]

sns.barplot(x=top_importances, y=top_features, ax=axes[0, 1], palette="Reds_r")
axes[0, 1].set_title('2. Top 10 "Red Flag" Words', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Importance Score')
axes[0, 1].set_ylabel('Keywords')

# --- Logic for Probabilities (Needed for ROC and PR Curves) ---
if hasattr(classifier, "predict_proba"):
    y_scores = classifier.predict_proba(X_test_vec)[:, 1]
else:
    y_scores = classifier.decision_function(X_test_vec)

# --- Graph 3: ROC Curve ---
fpr, tpr, thresholds = roc_curve(y_test, y_scores)
roc_auc = auc(fpr, tpr)

axes[1, 0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
axes[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[1, 0].set_xlim([0.0, 1.0])
axes[1, 0].set_ylim([0.0, 1.05])
axes[1, 0].set_xlabel('False Positive Rate')
axes[1, 0].set_ylabel('True Positive Rate')
axes[1, 0].set_title('3. Receiver Operating Characteristic (ROC)', fontsize=14, fontweight='bold')
axes[1, 0].legend(loc="lower right")

# --- Graph 4: Precision-Recall Curve ---
precision, recall, _ = precision_recall_curve(y_test, y_scores)
pr_auc = average_precision_score(y_test, y_scores)

axes[1, 1].plot(recall, precision, color='purple', lw=2, label=f'PR curve (AP = {pr_auc:.2f})')
axes[1, 1].set_xlim([0.0, 1.0])
axes[1, 1].set_ylim([0.0, 1.05])
axes[1, 1].set_xlabel('Recall (Sensitivity)')
axes[1, 1].set_ylabel('Precision')
axes[1, 1].set_title('4. Precision-Recall Curve', fontsize=14, fontweight='bold')
axes[1, 1].legend(loc="lower left")

plt.tight_layout()
# Save the massive 4-graph image!
plt.savefig("models/training_evaluation.png", dpi=300)
plt.show()
# ==========================================

# 6. Save the trained models for app.py
with open("models/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("models/redflag_classifier.pkl", "wb") as f:
    pickle.dump(classifier, f)

print(f"✅ Success: {classifier.__class__.__name__} trained, evaluated, and saved to 'models/' folder!")