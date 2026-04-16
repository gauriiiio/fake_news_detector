import streamlit as st
import joblib
import re
import os
import math
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

# Try importing trafilatura safely
TRAFILATURA_AVAILABLE = True
try:
    import trafilatura
except Exception:
    TRAFILATURA_AVAILABLE = False

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)

# -----------------------------
# Paths
# -----------------------------
MODEL_PATH = "models/fake_news_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

# -----------------------------
# Source Credibility Database
# -----------------------------
HIGH_CREDIBILITY_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "nytimes.com",
    "theguardian.com", "washingtonpost.com", "npr.org", "cnn.com",
    "wsj.com", "forbes.com", "bloomberg.com", "economist.com",
    "hindustantimes.com", "thehindu.com", "indianexpress.com",
    "timesofindia.indiatimes.com", "ndtv.com", "livemint.com"
}

MEDIUM_CREDIBILITY_DOMAINS = {
    "foxnews.com", "usatoday.com", "news18.com", "zeenews.india.com",
    "firstpost.com", "deccanherald.com", "moneycontrol.com",
    "cnbc.com", "abcnews.go.com", "nbcnews.com", "cbsnews.com"
}

LOW_TRUST_KEYWORDS = [
    "truth", "viral", "patriot", "freedom", "shocking", "breaking", "exposed",
    "uncensored", "realnews", "dailybuzz", "worldnewsnow", "alert"
]

# -----------------------------
# Helpers
# -----------------------------
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def combine_input_text(headline: str = "", article_text: str = "") -> str:
    combined = f"{headline} {article_text}".strip()
    return clean_text(combined)


def get_domain(url: str) -> str:
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.replace("www.", "").lower()
        return domain if domain else "Unknown"
    except:
        return "Unknown"


def score_source_credibility(domain: str):
    """
    Returns (score out of 100, label, explanation)
    """
    if not domain or domain == "Unknown":
        return 50, "UNKNOWN", "No source domain available. Neutral baseline applied."

    if domain in HIGH_CREDIBILITY_DOMAINS:
        return 90, "HIGH", "This domain is in the trusted/high-credibility source list."

    if domain in MEDIUM_CREDIBILITY_DOMAINS:
        return 70, "MEDIUM", "This domain is in the medium-credibility source list."

    for keyword in LOW_TRUST_KEYWORDS:
        if keyword in domain:
            return 30, "LOW", "This domain contains patterns often seen in low-trust or sensational domains."

    return 50, "UNKNOWN", "This domain is not in the known source lists, so a neutral score is applied."


def get_hybrid_risk_label(ml_verdict: str, confidence_percent: float, source_label: str):
    """
    Combines model prediction + source credibility into a higher-level final risk assessment.
    """
    if ml_verdict == "FAKE":
        if source_label == "LOW":
            return "HIGH RISK"
        elif source_label == "UNKNOWN":
            return "ELEVATED RISK"
        elif source_label == "MEDIUM":
            return "MODERATE RISK"
        else:
            return "TEXT SUSPICIOUS"

    if ml_verdict == "REAL":
        if source_label == "HIGH":
            return "LOW RISK"
        elif source_label == "MEDIUM":
            return "LIKELY CREDIBLE"
        elif source_label == "UNKNOWN":
            return "VERIFY SOURCE"
        else:
            return "MIXED SIGNALS"

    if confidence_percent is not None and confidence_percent < 60:
        if source_label == "HIGH":
            return "UNCERTAIN BUT SOURCE STRONG"
        elif source_label == "LOW":
            return "UNCERTAIN - USE CAUTION"
        else:
            return "UNCERTAIN - VERIFY MANUALLY"

    return "REVIEW REQUIRED"


@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        st.error("❌ Model file not found. Please run `python train.py` first.")
        st.stop()

    if not os.path.exists(VECTORIZER_PATH):
        st.error("❌ Vectorizer file not found. Please run `python train.py` first.")
        st.stop()

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def extract_with_trafilatura(url: str):
    """
    Primary extraction method using trafilatura.
    Returns (title, text, error)
    """
    if not TRAFILATURA_AVAILABLE:
        return "", "", "Trafilatura not available."

    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return "", "", "Failed to download page with Trafilatura."

        extracted_text = trafilatura.extract(downloaded)
        if not extracted_text:
            return "", "", "Trafilatura could not extract readable article text."

        page_title = ""
        title_match = re.search(r"<title>(.*?)</title>", downloaded, re.IGNORECASE | re.DOTALL)
        if title_match:
            page_title = re.sub(r"\s+", " ", title_match.group(1)).strip()

        return page_title, extracted_text, None

    except Exception as e:
        return "", "", f"Trafilatura extraction failed: {str(e)}"


def extract_with_bs4(url: str):
    """
    Fallback extraction using requests + BeautifulSoup.
    Returns (title, text, error)
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"
        }
        response = requests.get(url, timeout=10, headers=headers)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
            tag.decompose()

        page_title = soup.title.string.strip() if soup.title and soup.title.string else ""

        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        paragraphs = [p for p in paragraphs if len(p.split()) > 5]

        extracted_text = " ".join(paragraphs)

        if len(extracted_text.split()) < 80 and soup.body:
            body_text = soup.body.get_text(" ", strip=True)
            body_text = re.sub(r"\s+", " ", body_text).strip()
            extracted_text = body_text

        if not extracted_text or len(extracted_text.split()) < 30:
            return page_title, "", "BeautifulSoup fallback could not extract enough article text."

        return page_title, extracted_text, None

    except Exception as e:
        return "", "", f"BeautifulSoup extraction failed: {str(e)}"


def extract_article_from_url(url: str):
    """
    Robust extraction pipeline:
    1) Trafilatura
    2) BeautifulSoup fallback
    Returns (title, text, domain, method_used, error)
    """
    if not url:
        return "", "", "", "", "No URL provided."

    domain = get_domain(url)

    title, text, error = extract_with_trafilatura(url)
    if text and len(text.split()) >= 30:
        return title, text, domain, "Trafilatura", None

    title_bs4, text_bs4, error_bs4 = extract_with_bs4(url)
    if text_bs4 and len(text_bs4.split()) >= 30:
        final_title = title_bs4 if title_bs4 else title
        return final_title, text_bs4, domain, "BeautifulSoup Fallback", None

    combined_error = f"Primary extraction failed: {error or 'Unknown'} | Fallback failed: {error_bs4 or 'Unknown'}"
    return "", "", domain, "None", combined_error


def get_probability_like_confidence(raw_score: float):
    """
    Converts model margin into a pseudo confidence %.
    Not a calibrated probability.
    """
    prob = 1 / (1 + math.exp(-raw_score))
    return round(prob * 100, 2)


def predict_news(model, vectorizer, headline="", article_text="", source_url=""):
    combined_text = combine_input_text(headline, article_text)

    if not combined_text:
        return {
            "error": "Please provide article text manually or enter a valid source URL."
        }

    vectorized = vectorizer.transform([combined_text])
    prediction = model.predict(vectorized)[0]

    raw_score = None
    confidence_percent = None

    if hasattr(model, "decision_function"):
        raw_score = float(model.decision_function(vectorized)[0])
        confidence_percent = get_probability_like_confidence(abs(raw_score))

    label = "REAL" if prediction == 1 else "FAKE"

    word_count = len(article_text.split()) if article_text else 0
    headline_length = len(headline.split()) if headline else 0

    source_domain = get_domain(source_url) if source_url else "Unknown"
    source_score, source_label, source_explanation = score_source_credibility(source_domain)

    final_verdict = label
    if confidence_percent is not None and confidence_percent < 60:
        final_verdict = "UNCERTAIN"

    hybrid_risk = get_hybrid_risk_label(final_verdict, confidence_percent, source_label)

    return {
        "prediction": label,
        "final_verdict": final_verdict,
        "hybrid_risk": hybrid_risk,
        "raw_score": round(raw_score, 4) if raw_score is not None else None,
        "confidence_percent": confidence_percent,
        "source_url": source_url if source_url else None,
        "source_domain": source_domain,
        "source_score": source_score,
        "source_label": source_label,
        "source_explanation": source_explanation,
        "word_count": word_count,
        "headline_length": headline_length
    }


# -----------------------------
# Load Model
# -----------------------------
model, vectorizer = load_artifacts()

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.7rem;
            font-weight: 800;
            text-align: center;
            margin-bottom: 0.25rem;
            color: #f9fafb;
        }
        .sub-title {
            text-align: center;
            color: #cbd5e1;
            font-size: 1rem;
            margin-bottom: 2rem;
        }
        .analysis-card {
            padding: 1rem 1.2rem;
            border-radius: 16px;
            border: 1px solid #334155;
            background-color: #0f172a;
            color: #e2e8f0;
            margin-top: 0.5rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">📰 Fake News Detection System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Hybrid AI Detection: Text Classification + Source Credibility Analysis</div>',
    unsafe_allow_html=True
)

# -----------------------------
# Session State
# -----------------------------
if "auto_headline" not in st.session_state:
    st.session_state.auto_headline = ""

if "auto_article_text" not in st.session_state:
    st.session_state.auto_article_text = ""

# -----------------------------
# Main Layout (Single Column)
# -----------------------------
st.markdown("## ✍️ Input News Content")

source_url = st.text_input(
    "Source URL (Optional)",
    placeholder="https://example.com/news-article"
)

extract_clicked = st.button("🌐 Extract From URL", use_container_width=True)

if extract_clicked:
    if not source_url.strip():
        st.warning("Please enter a URL first.")
    else:
        with st.spinner("Extracting article content from URL..."):
            extracted_title, extracted_text, extracted_domain, extraction_method, extraction_error = extract_article_from_url(source_url.strip())

        if extraction_error:
            st.error(
                "This website blocked automated extraction or the article could not be parsed. "
                "Please try another public news URL or paste the article text manually."
            )
            with st.expander("Technical details"):
                st.code(extraction_error)
        else:
            st.session_state.auto_headline = extracted_title
            st.session_state.auto_article_text = extracted_text
            st.success(f"Article extracted successfully from: {extracted_domain}")

headline = st.text_input(
    "Headline",
    value=st.session_state.auto_headline,
    placeholder="Enter the news headline..."
)

article_text = st.text_area(
    "Article Text",
    value=st.session_state.auto_article_text,
    placeholder="Paste the full article content here OR use URL extraction...",
    height=320
)

analyze = st.button("🔍 Analyze News", use_container_width=True)

# -----------------------------
# Prediction Section
# -----------------------------
if analyze:
    result = predict_news(
        model=model,
        vectorizer=vectorizer,
        headline=headline,
        article_text=article_text,
        source_url=source_url
    )

    if "error" in result:
        st.warning(result["error"])
    else:
        st.markdown("---")
        st.markdown("## 📊 Analysis Result")

        verdict = result["final_verdict"]
        base_prediction = result["prediction"]
        confidence = result["confidence_percent"]
        hybrid_risk = result["hybrid_risk"]

        # Final Verdict
        if verdict == "REAL":
            st.success(f"✅ Final Verdict: {verdict}")
        elif verdict == "FAKE":
            st.error(f"🚨 Final Verdict: {verdict}")
        else:
            st.warning(f"⚠️ Final Verdict: {verdict}")

        st.caption(f"Base Model Prediction: {base_prediction}")

        # Hybrid Risk Assessment
        st.markdown("### 🧩 Hybrid Risk Assessment")
        if hybrid_risk in ["LOW RISK", "LIKELY CREDIBLE", "UNCERTAIN BUT SOURCE STRONG"]:
            st.success(f"{hybrid_risk}")
        elif hybrid_risk in ["MODERATE RISK", "VERIFY SOURCE", "TEXT SUSPICIOUS", "MIXED SIGNALS"]:
            st.warning(f"{hybrid_risk}")
        else:
            st.error(f"{hybrid_risk}")

        # Metrics
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Confidence", f"{confidence}%" if confidence is not None else "N/A")

        with c2:
            st.metric("Word Count", result["word_count"])

        with c3:
            st.metric("Headline Words", result["headline_length"])

        with c4:
            st.metric("Raw Model Score", result["raw_score"] if result["raw_score"] is not None else "N/A")

        # Confidence bar
        if confidence is not None:
            st.markdown("### 📈 Confidence Meter")
            st.progress(min(int(confidence), 100))

        # Source analysis
        st.markdown("### 🌐 Source Credibility Analysis")
        st.write(f"**URL:** {result['source_url'] if result['source_url'] else 'Not provided'}")
        st.write(f"**Domain:** {result['source_domain']}")
        st.write(f"**Credibility Label:** {result['source_label']}")
        st.write(f"**Credibility Score:** {result['source_score']} / 100")
        st.info(result["source_explanation"])

        # Interpretation
        st.markdown("### 📝 Interpretation")
        st.markdown(
            f"""
            <div class="analysis-card">
                This system combines <b>text-based machine learning classification</b> with <b>source credibility analysis</b>.
                The article was classified as <b>{verdict}</b>, while the source domain was rated <b>{result['source_label']}</b>.
                The resulting hybrid assessment is <b>{hybrid_risk}</b>.
                This should be treated as an <b>AI-assisted screening result</b>, not a definitive fact-check.
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption(
    "⚠️ Disclaimer: This system is an AI-assisted misinformation screening tool combining text analysis and source credibility heuristics. "
    "It is not a definitive fact-checking engine."
)