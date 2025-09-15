# app.py
import os
import re
import shutil
import docx2txt
import PyPDF2
import pandas as pd
import numpy as np
from flask import Flask, redirect, request, render_template, send_file, url_for, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sentence_transformers import SentenceTransformer

# --------------------
# NLTK Setup (run once)
# --------------------
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except Exception as e:
    print(f"NLTK download warning: {e}")

# --------------------
# App Setup
# --------------------
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
RESUME_FOLDER = os.path.join(UPLOAD_FOLDER, "resumes")
SHORTLISTED_FOLDER = os.path.join(UPLOAD_FOLDER, "shortlisted")
DOWNLOAD_FOLDER = os.path.join(UPLOAD_FOLDER, "download_resume")
os.makedirs(RESUME_FOLDER, exist_ok=True)
os.makedirs(SHORTLISTED_FOLDER, exist_ok=True)
os.makedirs(DOWNLOAD_FOLDER, exist_ok=True)

# Files to log feedback & features
FEEDBACK_FILE = os.path.join(UPLOAD_FOLDER, "feedback_log.csv")          # raw decisions
FEEDBACK_FEATURES_FILE = os.path.join(UPLOAD_FOLDER, "feedback_features.csv")  # features + label
RANKED_XLSX = os.path.join(UPLOAD_FOLDER, "ranked_candidates.xlsx")

# Semantic model (Sentence-BERT)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
sbert = SentenceTransformer(EMBEDDING_MODEL_NAME)

# --------------------
# Helpers
# --------------------
def extract_text_from_docx(file_path):
    try:
        return docx2txt.process(file_path) or ""
    except Exception:
        return ""

def extract_text_from_pdf(file_path):
    text = ""
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " "
    except Exception:
        pass
    return text

def extract_text(path):
    path = path.lower()
    if path.endswith(".docx"):
        return extract_text_from_docx(path)
    elif path.endswith(".pdf"):
        return extract_text_from_pdf(path)
    else:
        return ""

def preprocess(text):
    try:
        text = (text or "").lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        tokens = nltk.word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        tokens = [w for w in tokens if w not in stop_words and len(w) > 1]
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(w) for w in tokens]
        return " ".join(tokens)
    except Exception as e:
        print(f"Preprocessing error: {e}")
        # Fallback: simple text cleaning
        text = (text or "").lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        return ' '.join(text.split())

def extract_years_experience(text):
    if not text:
        return 0
    matches = re.findall(r'(\d{1,2})\+?\s*(?:years|yrs)', text.lower())
    nums = [int(m) for m in matches] if matches else []
    return max(nums) if nums else 0

def extract_required_years_from_jd(jd_text):
    if not jd_text:
        return 0
    matches = re.findall(r'(\d{1,2})\+?\s*(?:years|yrs)', jd_text.lower())
    nums = [int(m) for m in matches] if matches else []
    return max(nums) if nums else 0

def extract_qualifications(text):
    qualifications = []
    common_qualifications = ["phd", "doctor", "bachelor", "master", "mba", "bsc", "msc", "btech", "mtech", "bs", "ms"]
    lower = (text or "").lower()
    for q in common_qualifications:
        if re.search(r'\b' + re.escape(q) + r'\b', lower):
            qualifications.append(q.upper())
    return list(set(qualifications)) if qualifications else ["NOT_MENTIONED"]

def extract_skills_from_text(text):
    # naive skills list; augment with your domain skills
    SKILL_VOCAB = [
        "python","sql","excel","tableau","powerbi","r","java","c++","aws","azure",
        "docker","kubernetes","pandas","numpy","scikit","tensorflow","keras","spark",
        "hadoop","git","javascript","react","node","Oracle","MS Access","MS SQL","SSAS","SSRS","SSIS","Data Warehouse","OLAP"
    ]
    found = set()
    lower = (text or "").lower()
    for s in SKILL_VOCAB:
        if re.search(r'\b' + re.escape(s) + r'\b', lower):
            found.add(s)
    return sorted(found) if found else []

def compute_skill_match_ratio(resume_skills, jd_skills):
    if not jd_skills:
        return 0.0
    return len(set(resume_skills).intersection(set(jd_skills))) / max(1, len(set(jd_skills)))

# --------------------
# Routes
# --------------------
@app.route('/a')
def d():
    return render_template('a.html')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/rank', methods=['POST', 'GET'])
def rank_resumes():
    if request.method == "GET":
        return render_template('index.html')

    try:
        job_description = request.form.get('job_description', '')
        files = request.files.getlist('resumes')

        # Save uploaded resumes
        resumes_raw = {}
        for file in files:
            if file and file.filename:
                save_path = os.path.join(RESUME_FOLDER, file.filename)
                file.save(save_path)
                resumes_raw[file.filename] = extract_text(save_path)

        # Preprocess
        processed_resumes = {name: preprocess(txt) for name, txt in resumes_raw.items()}
        processed_jd = preprocess(job_description)
        jd_tokens = set(processed_jd.split())

        # TF-IDF similarity
        documents = list(processed_resumes.values()) + [processed_jd]
        vectorizer = TfidfVectorizer(max_features=5000)
        if len(documents) >= 2:
            tfidf_matrix = vectorizer.fit_transform(documents)
            resume_vectors = tfidf_matrix[:-1]
            jd_vector = tfidf_matrix[-1]
            tfidf_similarities = cosine_similarity(resume_vectors, jd_vector).flatten()
        else:
            tfidf_similarities = np.array([0.0] * len(processed_resumes))

        # SBERT semantic similarity
        try:
            # Create embeddings for each resume and the JD
            resume_texts_for_embed = [resumes_raw[n] for n in processed_resumes.keys()]
            resume_embeddings = sbert.encode(resume_texts_for_embed, convert_to_numpy=True, normalize_embeddings=True)
            jd_embedding = sbert.encode([job_description], convert_to_numpy=True, normalize_embeddings=True)[0]
            sbert_sims = (resume_embeddings @ jd_embedding).astype(float)  # dot product = cosine when normalized
        except Exception:
            sbert_sims = np.array([0.0] * len(processed_resumes))

        # Build ranking and feature rows
        rows = []
        threshold = float(request.form.get('threshold', 0.35))
        for idx, name in enumerate(processed_resumes.keys()):
            raw_text = resumes_raw[name]
            years_exp = extract_years_experience(raw_text)
            required_jd_years = extract_required_years_from_jd(job_description)
            qual = extract_qualifications(raw_text)
            resume_skills = extract_skills_from_text(raw_text)
            jd_skills = extract_skills_from_text(job_description)
            skill_match_ratio = compute_skill_match_ratio(resume_skills, jd_skills)

            tfidf_score = float(tfidf_similarities[idx]) if idx < len(tfidf_similarities) else 0.0
            sbert_score = float(sbert_sims[idx]) if idx < len(sbert_sims) else 0.0
            # Enhanced combined score with better weighting
            combined_score = 0.5 * sbert_score + 0.3 * tfidf_score + 0.2 * skill_match_ratio
            # Boost score if experience matches requirements
            if required_jd_years > 0 and years_exp >= required_jd_years:
                combined_score = min(1.0, combined_score * 1.1)
            # Ensure score is between 0 and 1
            combined_score = max(0.0, min(1.0, combined_score))

            shortlisted = combined_score >= threshold

            if shortlisted:
                # copy original file to shortlisted
                src = os.path.join(RESUME_FOLDER, name)
                dst = os.path.join(SHORTLISTED_FOLDER, name)
                try:
                    shutil.copy(src, dst)
                except Exception:
                    pass

            rows.append({
                "Resume File": name,
                "Match Score": round(combined_score, 4),
                "TFIDF Score": round(tfidf_score, 4),
                "SBERT Score": round(sbert_score, 4),
                "Skill Match Ratio": round(skill_match_ratio, 4),
                "Years of Experience": years_exp,
                "JD Required Years": required_jd_years,
                "Qualifications": ";".join(qual),
                "Resume Skills": ";".join(resume_skills),
                "JD Skills": ";".join(jd_skills),
                "Shortlisted": shortlisted,
                "Matched Skills": ";".join(list(set(resume_skills).intersection(set(jd_skills))))
            })

        # Save ranked results to Excel for download & display
        df = pd.DataFrame(rows).sort_values("Match Score", ascending=False)
        df.to_excel(RANKED_XLSX, index=False)

        # Store the ranking table (for display)
        return render_template('results.html', results=df.to_dict(orient="records"))
    
    except Exception as e:
        error_msg = f"Error processing resumes: {str(e)}"
        print(f"Ranking error: {error_msg}")
        return render_template('error.html', error_message=error_msg), 500

@app.route('/download')
def download_file():
    if os.path.exists(RANKED_XLSX):
        return send_file(RANKED_XLSX, as_attachment=True)
    return "No file"

@app.route('/download_resume/<filename>')
def download_resume(filename):
    try:
        file_path = os.path.join(RESUME_FOLDER, filename)
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True)
        else:
            # Try shortlisted folder
            shortlisted_path = os.path.join(SHORTLISTED_FOLDER, filename)
            if os.path.exists(shortlisted_path):
                return send_file(shortlisted_path, as_attachment=True)
            else:
                return "File not found", 404
    except Exception as e:
        return f"Error downloading file: {str(e)}", 500

@app.route('/feedback_stats')
def feedback_stats():
    try:
        stats = {"accepted": 0, "rejected": 0, "total": 0}
        if os.path.exists(FEEDBACK_FILE):
            df = pd.read_csv(FEEDBACK_FILE, on_bad_lines='skip')
            stats["accepted"] = len(df[df['Decision'] == 'Accepted'])
            stats["rejected"] = len(df[df['Decision'] == 'Rejected'])
            stats["total"] = len(df)
        return jsonify(stats)
    except Exception as e:
        return jsonify({"accepted": 0, "rejected": 0, "total": 0, "error": str(e)})

@app.route('/feedback', methods=['POST'])
def feedback():
    try:
        # Expect the form to send resume_file and decision ("Accepted"/"Rejected")
        resume_file = request.form.get('resume_file')
        decision = request.form.get('decision')  # Accepted / Rejected

        # Save raw feedback (minimal)
        fb_row = {"Resume File": resume_file, "Decision": decision}
        if os.path.exists(FEEDBACK_FILE):
            pd.DataFrame([fb_row]).to_csv(FEEDBACK_FILE, mode='a', header=False, index=False, quoting=1)
        else:
            pd.DataFrame([fb_row]).to_csv(FEEDBACK_FILE, index=False, quoting=1)

        # Also save *feature-level* snapshot for training
        full_ranked = pd.read_excel(RANKED_XLSX) if os.path.exists(RANKED_XLSX) else None
        if full_ranked is not None:
            match_row = full_ranked[full_ranked["Resume File"] == resume_file]
            if not match_row.empty:
                feat_row = match_row.iloc[0].to_dict()
                # add label column as 1/0
                feat_row["label"] = 1 if decision.lower().startswith("a") else 0
                # append to feedback features csv
                if os.path.exists(FEEDBACK_FEATURES_FILE):
                    pd.DataFrame([feat_row]).to_csv(FEEDBACK_FEATURES_FILE, mode='a', header=False, index=False, quoting=1)
                else:
                    pd.DataFrame([feat_row]).to_csv(FEEDBACK_FEATURES_FILE, index=False, quoting=1)

        # Return JSON response for AJAX
        return jsonify({"success": True, "message": f"Feedback recorded: {decision}"})
    
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/retrain', methods=['GET'])
def retrain():
    # Check if this is an AJAX request for actual training
    if request.args.get('action') == 'train':
        try:
            from train_feedback_model import train_and_save
            msg = train_and_save()
            return jsonify({"success": True, "message": msg})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500
    else:
        # Render the training page
        return render_template('retrain.html')

if __name__ == '__main__':
    app.run(debug=True)