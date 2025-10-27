from flask import Flask, request, jsonify
import fitz  # PyMuPDF
import io, os, re, json
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np

# biterm package (pip install biterm)
from biterm.utility import vec_to_biterms
from biterm.btm import oBTM

# Optional: OCR
try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# NLTK for tokenization/stopwords
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
nltk.data.path.append(os.path.join(os.path.dirname(__file__), 'venv', 'nltk_data'))
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except Exception:
    pass

app = Flask(__name__)
UPLOAD_FOLDER = './uploads_btm'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def extract_text_from_pdf(path):
    doc = fitz.open(path)
    text = ""
    for page in doc:
        page_text = page.get_text("text") or ""
        if not page_text.strip() and OCR_AVAILABLE:
            # OCR fallback
            pix = page.get_pixmap()
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            page_text = pytesseract.image_to_string(img)
        text += page_text + " "
    doc.close()
    return text

def simple_preprocess(text, lang='english'):
    # basic cleaning and tokenization; returns joined string
    text = text.lower()
    # keep letters and basic spaces (for many languages)
    text = re.sub(r'[^0-9a-zA-Z\s]', ' ', text)
    tokens = word_tokenize(text)
    try:
        stops = set(stopwords.words(lang))
    except Exception:
        stops = set()
    tokens = [t for t in tokens if len(t) > 2 and t not in stops]
    return " ".join(tokens)

@app.route('/train_btm', methods=['POST'])
def train_btm():
    pdf_files = request.files.getlist('pdfs')
    if not pdf_files:
        return jsonify({"error": "No files found in form-data with key 'pdfs'."}), 400

    try:
        num_topics = int(request.form.get('num_topics', 10))
    except ValueError:
        num_topics = 10
    try:
        iterations = int(request.form.get('iterations', 50))
    except ValueError:
        iterations = 50
    lang = request.form.get('lang', 'english')

    texts = []
    filenames = []
    for f in pdf_files:
        filename = f.filename or 'file.pdf'
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        f.save(save_path)
        text = extract_text_from_pdf(save_path)
        print(f"[BTM] File: {filename} len(text)={len(text)}")
        processed = simple_preprocess(text, lang=lang)
        if processed.strip():
            texts.append(processed)
            filenames.append(filename)
        else:
            print(f"[BTM] WARNING: file {filename} produced no tokens after preprocessing")

    if not texts:
        return jsonify({"error": "No valid text extracted from PDFs."}), 400

    # Vectorize texts
    vec = CountVectorizer()
    X = vec.fit_transform(texts).toarray()
    if X.shape[1] == 0:
        return jsonify({"error": "Vocabulary empty after vectorization."}), 400
    vocab = np.array(vec.get_feature_names_out())

    # Create biterms from matrix X
    biterms = vec_to_biterms(X)
    if len(biterms) == 0:
        return jsonify({"error": "No biterms generated from corpus."}), 400

    # Train BTM
    btm = oBTM(num_topics=num_topics, V=vocab)
    try:
        # try single-fit API
        try:
            topics_docs = btm.fit_transform(biterms, iterations=iterations)
            doc_topics_arr = np.array(topics_docs)
        except Exception:
            btm.fit(biterms, iterations=iterations)
            doc_topics_arr = np.array(btm.transform(biterms))
    except Exception as e:
        return jsonify({"error": "BTM training failed", "detail": str(e)}), 500

    # Topic-word probabilities: btm.phi_wz is V x K (repo), so transpose to K x V
    try:
        phi = np.array(btm.phi_wz).T
    except Exception:
        phi = np.zeros((num_topics, len(vocab)))

    # Build topics list (top words per topic)
    topics_list = []
    top_n = 20
    for k in range(num_topics):
        probs = phi[k]
        if probs.sum() == 0:
            top_indices = []
        else:
            top_indices = probs.argsort()[-top_n:][::-1]
        words = []
        for idx in top_indices:
            words.append({"word": str(vocab[idx]), "score": float(probs[idx])})
        topics_list.append({"topic_id": k, "words": words})

    # Build document-topic distributions and dominant topic
    documents_out = []
    topic_counts = [0] * num_topics
    for i in range(len(texts)):
        probs = doc_topics_arr[i] if i < doc_topics_arr.shape[0] else np.zeros(num_topics)
        s = float(probs.sum()) if probs.sum() > 0 else 1.0
        probs_norm = (probs / s).tolist()
        dominant = int(np.argmax(probs)) if probs.sum() > 0 else -1
        if dominant >= 0:
            topic_counts[dominant] += 1
        distribution = [{"topic_id": j, "probability": float(probs_norm[j])} for j in range(num_topics)]
        documents_out.append({
            "document": filenames[i],
            "dominant_topic": dominant,
            "distribution": distribution
        })

    total_docs = len(texts)
    topic_percentages = [{"topic_id": j, "percentage": round((topic_counts[j] / total_docs) * 100, 2)} for j in range(num_topics)]

    result = {
        "num_documents": total_docs,
        "num_topics": num_topics,
        "vocab_size": int(len(vocab)),
        "topics": topics_list,
        "topic_percentages": topic_percentages,
        "document_topics": documents_out
    }

    out_path = os.path.join(UPLOAD_FOLDER, "btm_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5001)
