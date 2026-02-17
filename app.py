import math
import streamlit as st
import numpy as np
import nltk
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import difflib
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------------------
# NLTK
# ---------------------------
nltk.download("punkt", quiet=True)

# ---------------------------
# Device
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Load GPT-2 once
# ---------------------------
@st.cache_resource
def load_gpt2():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    model.eval()
    return tokenizer, model

tokenizer_gpt2, model_gpt2 = load_gpt2()

# ---------------------------
# Core Logic
# ---------------------------
def compute_tfidf_similarities(query_text, reference_texts):
    corpus = [query_text] + reference_texts
    vectorizer = TfidfVectorizer(ngram_range=(1,3), lowercase=True)
    tfidf = vectorizer.fit_transform(corpus)
    sims = cosine_similarity(tfidf[0], tfidf[1:])[0]
    return sims

def get_matching_snippets(query, reference, max_snippets=5):
    matcher = difflib.SequenceMatcher(None, query, reference)
    blocks = matcher.get_matching_blocks()
    snippets = []

    for b in reversed(blocks):
        i, j, size = b
        if size <= 25:
            continue

        start = max(0, i-40)
        end = min(len(query), i+size+40)
        context = query[start:end].replace("\n", " ")

        snippets.append(context)
        if len(snippets) >= max_snippets:
            break

    return snippets

def compute_exact_coverage(query, reference):
    window = 50
    i = 0
    matched = 0
    total = 0

    while i < len(query):
        seg = query[i:i+window]
        total += len(seg)
        if seg.strip() and seg in reference:
            matched += len(seg)
            i += window
        else:
            i += window // 4

    return matched / total if total else 0.0

def perplexity_of_text(text):
    enc = tokenizer_gpt2(text, return_tensors="pt", truncation=True, max_length=512)
    input_ids = enc.input_ids.to(device)

    with torch.no_grad():
        loss = model_gpt2(input_ids, labels=input_ids).loss.item()

    return math.exp(loss)

def ai_sentence_flags(text, threshold=40.0):
    sents = sent_tokenize(text)
    results = []

    for s in sents:
        ppl = perplexity_of_text(s)
        results.append((s, ppl, ppl < threshold))

    return results

# ---------------------------
# UI
# ---------------------------
st.set_page_config(page_title="GHOST Plagiarism + AI Checker", layout="wide")
st.title("🧠 GHOST Plagiarism + AI Checker")

query = st.text_area("📌 Paste your text to check", height=200)

st.subheader("📚 Paste reference sources (one per box)")

ref1 = st.text_area("Reference 1", height=120)
ref2 = st.text_area("Reference 2", height=120)
ref3 = st.text_area("Reference 3", height=120)

ppl_thresh = st.slider("AI Perplexity Threshold (lower = more AI-like)", 10.0, 100.0, 40.0)

if st.button("Run Analysis"):
    if not query.strip():
        st.error("❌ Paste your main text first")
        st.stop()

    reference_texts = [r for r in [ref1, ref2, ref3] if r.strip()]

    if not reference_texts:
        st.error("❌ Paste at least one reference text")
        st.stop()

    sims = compute_tfidf_similarities(query, reference_texts)
    max_tfidf = float(np.max(sims)) if len(sims) else 0.0

    st.subheader("📄 Plagiarism Report")

    total_coverage = 0.0

    for i, ref in enumerate(reference_texts):
        tfidf_score = float(sims[i])
        coverage = compute_exact_coverage(query, ref)
        total_coverage = max(total_coverage, coverage)

        snippets = get_matching_snippets(query, ref)

        st.markdown(f"### 📁 Reference {i+1}")
        st.write(f"TF-IDF Similarity: `{tfidf_score:.3f}`")
        st.write(f"Exact Coverage: `{coverage*100:.2f}%`")

        if snippets:
            st.write("Top matching snippets:")
            for s in snippets:
                st.code(s)

    estimated_plagiarism = 0.6 * max_tfidf + 0.4 * total_coverage

    st.subheader("📊 Overall Score")
    st.metric("Max TF-IDF Similarity", round(max_tfidf, 3))
    st.metric("Estimated Plagiarism %", f"{estimated_plagiarism*100:.2f}%")

    st.subheader("🤖 AI-Origin Detection")

    flags = ai_sentence_flags(query, ppl_thresh)

    for sent, ppl, flagged in flags:
        if flagged:
            st.error(f"[AI-likely] (PPL={round(ppl,2)}) {sent}")
        else:
            st.success(f"[Human-likely] (PPL={round(ppl,2)}) {sent}")
