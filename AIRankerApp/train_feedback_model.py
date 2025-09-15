# train_feedback_model.py
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score

# Paths
UPLOAD_FOLDER = "uploads"
RESUME_FOLDER = os.path.join(UPLOAD_FOLDER, "resumes")
FEEDBACK_FILE = os.path.join(UPLOAD_FOLDER, "feedback_log.csv")
FEEDBACK_FEATURES_FILE = os.path.join(UPLOAD_FOLDER, "feedback_features.csv")
MODEL_FILE = os.path.join(UPLOAD_FOLDER, "resume_model.pkl")
VECTORIZER_FILE = os.path.join(UPLOAD_FOLDER, "vectorizer.pkl")

def train_and_save():
    """
    Trains a model from recruiter feedback.
    - If feedback_features.csv exists -> trains GradientBoosting on structured features.
    - Else if feedback_log.csv exists -> trains Logistic Regression on raw text.
    """

    # Case 1: Structured features available
    if os.path.exists(FEEDBACK_FEATURES_FILE):
        print("🔹 Training with structured features (feature-rich model)...")
        try:
            df = pd.read_csv(FEEDBACK_FEATURES_FILE, on_bad_lines='skip')
        except Exception as e:
            print(f"Error reading feedback_features.csv: {e}")
            # Try with different separator or quoting
            try:
                df = pd.read_csv(FEEDBACK_FEATURES_FILE, sep=',', quotechar='"', on_bad_lines='skip')
            except:
                raise ValueError(f"Cannot parse feedback_features.csv: {e}")

        if "label" not in df.columns:
            raise ValueError("feedback_features.csv must include a 'label' column (1=Accepted,0=Rejected).")

        # Select numeric features
        feature_cols = [c for c in df.columns if c not in ["Resume File", "Qualifications", "Resume Skills", "JD Skills", "Shortlisted", "label"]]
        X = df[feature_cols].fillna(0).astype(float)
        y = df["label"].astype(int)

        # ✅ Check for label diversity
        if len(set(y)) < 2:
            raise ValueError(
                f"Not enough label diversity. Found only labels: {set(y)}. "
                "Please include at least some Accepted and some Rejected resumes in feedback."
            )

        # Pipeline
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(random_state=42))
        ])

        param_grid = {
            "clf__n_estimators": [50, 100],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [3, 5]
        }

        cv = StratifiedKFold(n_splits=min(5, max(2, int(len(y)/10))), shuffle=True, random_state=42)

        grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=1)
        grid.fit(X, y)

        best = grid.best_estimator_
        preds = grid.predict(X)
        proba = grid.predict_proba(X)[:, 1]

        acc = accuracy_score(y, preds)
        auc = roc_auc_score(y, proba)

        # Save model
        joblib.dump(best, MODEL_FILE)
        return f"Feature-based model trained!\nBest params: {grid.best_params_}\nTrain Acc: {acc:.3f}\nTrain AUC: {auc:.3f}"

    # Case 2: Only raw feedback available
    elif os.path.exists(FEEDBACK_FILE):
        print("🔹 Training with text only (baseline model)...")
        try:
            feedback = pd.read_csv(FEEDBACK_FILE, on_bad_lines='skip')
        except Exception as e:
            print(f"Error reading feedback_log.csv: {e}")
            try:
                feedback = pd.read_csv(FEEDBACK_FILE, sep=',', quotechar='"', on_bad_lines='skip')
            except:
                raise ValueError(f"Cannot parse feedback_log.csv: {e}")
        if "Resume File" not in feedback or "Decision" not in feedback:
            raise ValueError("feedback_log.csv must have 'Resume File' and 'Decision' columns.")

        feedback["label"] = feedback["Decision"].map({"Accepted": 1, "Rejected": 0})
        feedback = feedback.dropna(subset=["label"])

        texts, labels = [], []
        for _, row in feedback.iterrows():
            fname = row["Resume File"]
            resume_path = os.path.join(RESUME_FOLDER, fname)
            if not os.path.exists(resume_path):
                continue
            # Read file text
            try:
                import docx2txt, PyPDF2
                if fname.lower().endswith(".docx"):
                    text = docx2txt.process(resume_path)
                elif fname.lower().endswith(".pdf"):
                    text = ""
                    with open(resume_path, "rb") as f:
                        reader = PyPDF2.PdfReader(f)
                        for page in reader.pages:
                            page_text = page.extract_text()
                            if page_text:
                                text += page_text + " "
                else:
                    text = ""
            except Exception:
                text = ""

            if text.strip():
                texts.append(text)
                labels.append(row["label"])

        if len(texts) < 5:
            raise ValueError("⚠️ Not enough labeled resumes. Need at least 5 Accepted/Rejected examples.")

        # ✅ Check for label diversity
        if len(set(labels)) < 2:
            raise ValueError(
                f"⚠️ Not enough label diversity. Found only labels: {set(labels)}. "
                "Please include at least some Accepted and some Rejected resumes in feedback."
            )

        vectorizer = TfidfVectorizer(max_features=5000)
        X = vectorizer.fit_transform(texts)

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X, labels)

        joblib.dump(clf, MODEL_FILE)
        joblib.dump(vectorizer, VECTORIZER_FILE)
        return "✅ Text-only model trained and saved successfully!"

    else:
        raise FileNotFoundError("⚠️ No feedback data found. Please collect recruiter decisions first.")

if __name__ == "__main__":
    print(train_and_save())
