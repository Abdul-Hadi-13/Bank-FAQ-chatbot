import json
import re
from pathlib import Path

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Page setup ──────────────────────────────────────────────
st.set_page_config(
    page_title="SmartBank Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

# ── Creative UI styles ──────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp {
    background: linear-gradient(145deg, #07101f 0%, #0c1a32 40%, #0a1628 100%);
    color: #E8EDF5;
}

/* glowing top bar */
.stApp::before {
    content: '';
    position: fixed; top: 0; left: 0; right: 0; height: 3px; z-index: 999;
    background: linear-gradient(90deg, #3B82F6, #06B6D4, #8B5CF6, #3B82F6);
    background-size: 200% 100%;
    animation: shimmer 4s linear infinite;
}
@keyframes shimmer { 0% { background-position: 0% 0; } 100% { background-position: 200% 0; } }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a1528 0%, #0d1b33 100%);
    border-right: 1px solid rgba(59,130,246,0.15);
}

h1 { font-family: 'Playfair Display', serif !important; color: #F0F6FF !important; letter-spacing: -0.5px; }
h2, h3 { color: #F0F6FF !important; }

/* hero banner */
.hero {
    background: linear-gradient(135deg, rgba(37,99,235,0.25) 0%, rgba(6,182,212,0.12) 50%, rgba(139,92,246,0.18) 100%);
    border: 1px solid rgba(96,165,250,0.25);
    border-radius: 20px;
    padding: 28px 32px;
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: '🏦';
    position: absolute; right: 28px; top: 50%; transform: translateY(-50%);
    font-size: 64px; opacity: 0.12;
}
.hero h1 { margin: 0 0 6px 0; font-size: 2rem; }
.hero p  { margin: 0; color: #94A3B8; font-size: 1rem; }

/* glass cards */
.glass {
    background: rgba(15, 30, 55, 0.7);
    border: 1px solid rgba(59,130,246,0.18);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    backdrop-filter: blur(8px);
}
.glass h3 { margin-top: 0; font-size: 1.05rem; }
.cat-chip {
    display: inline-block;
    background: rgba(59,130,246,0.15);
    color: #93C5FD;
    border: 1px solid rgba(59,130,246,0.3);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    margin: 3px 4px 3px 0;
}
.tip {
    background: rgba(6,182,212,0.08);
    border-left: 3px solid #06B6D4;
    border-radius: 0 10px 10px 0;
    padding: 10px 14px;
    margin: 8px 0;
    font-size: 13px;
    color: #A5F3FC;
}

/* chat polish */
[data-testid="stChatMessage"] {
    background: rgba(15, 30, 55, 0.45);
    border: 1px solid rgba(59,130,246,0.12);
    border-radius: 14px;
    padding: 4px 8px;
    margin-bottom: 8px;
}
.stChatMessage [data-testid="stMarkdownContainer"] p { color: #E2E8F0; }

/* buttons */
.stButton > button {
    background: linear-gradient(135deg, #1e3a5f, #1e40af) !important;
    color: #E0E7FF !important;
    border: 1px solid rgba(96,165,250,0.35) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1e40af, #2563eb) !important;
    border-color: #60A5FA !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(37,99,235,0.3);
}

/* chat input */
[data-testid="stChatInput"] {
    border-radius: 16px !important;
    border: 1px solid rgba(59,130,246,0.3) !important;
    background: rgba(15,30,55,0.8) !important;
}

/* footer */
.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
    padding: 18px 0 8px;
    border-top: 1px solid rgba(59,130,246,0.1);
    margin-top: 24px;
}
.secure-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(16,185,129,0.12);
    color: #6EE7B7;
    border: 1px solid rgba(16,185,129,0.3);
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)

# ── NLP helpers ─────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

BANK_KEYWORDS = {
    "bank", "account", "iban", "transfer", "ibft", "card", "debit", "credit",
    "atm", "loan", "emi", "branch", "kyc", "otp", "mpin", "balance", "statement",
    "cheque", "check", "mobile banking", "internet banking", "helpline", "fraud",
    "pin", "withdraw", "deposit", "interest", "installment", "beneficiary", "swift",
    "savings", "current account", "credit card", "debit card", "smartbank",
    "payment", "bill", "topup", "top-up", "recharge", "complaint", "support",
    "password", "login", "app", "fee", "charge", "certificate", "islamic",
}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = word_tokenize(text)
    keep = [
        lemmatizer.lemmatize(t)
        for t in tokens
        if t not in stop_words and len(t) > 1
    ]
    return " ".join(keep)


def is_bank_related(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in BANK_KEYWORDS)


@st.cache_data
def load_faqs():
    path = Path(__file__).with_name("faqs.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    expanded = []
    for item in data:
        variants = [item["question"]] + item.get("aliases", [])
        for q in variants:
            expanded.append(
                {
                    "question": q,
                    "answer": item["answer"],
                    "category": item["category"],
                    "clean": clean_text(
                        q + " " + item["question"] + " " + item.get("answer", "")[:120]
                    ),
                }
            )
    return data, expanded


@st.cache_resource
def build_model(expanded_faqs):
    docs = [f["clean"] for f in expanded_faqs]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(docs)
    return vectorizer, matrix


def get_answer(query, expanded_faqs, vectorizer, matrix, threshold=0.18):
    cleaned = clean_text(query)
    if not cleaned.strip():
        return None

    q_vec = vectorizer.transform([cleaned])
    scores = cosine_similarity(q_vec, matrix).flatten()
    best_idx = int(scores.argmax())
    best_score = float(scores[best_idx])

    if best_score >= threshold * 0.75:
        return expanded_faqs[best_idx]
    return None


# ── Load data ───────────────────────────────────────────────
faqs, expanded_faqs = load_faqs()
vectorizer, tfidf_matrix = build_model(expanded_faqs)
categories = sorted(set(f["category"] for f in faqs))

WELCOME = (
    "👋 **Welcome to SmartBank!**\n\n"
    "I'm your friendly banking assistant. Ask me anything about:\n"
    "- 💳 Accounts, cards & PINs\n"
    "- 💸 Transfers, IBAN & payments\n"
    "- 🏠 Loans & installments\n"
    "- 🏧 ATM help & mobile banking\n\n"
    "🔒 I only share guidance — never live balances or real transactions."
)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME}]

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 SmartBank")
    st.markdown(
        '<span class="secure-badge">🔐 Secure · Guidance Only</span>',
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("### 🗂️ Browse topics")
    for cat in categories:
        count = sum(1 for f in faqs if f["category"] == cat)
        st.markdown(f'<span class="cat-chip">{cat} · {count}</span>', unsafe_allow_html=True)

    st.divider()
    st.markdown("### 💡 Quick questions")
    suggestions = [
        "How do I open a new bank account?",
        "My debit card is lost or stolen",
        "How do I transfer money to another bank?",
        "ATM did not dispense cash",
        "How can I apply for a personal loan?",
        "I forgot my mobile banking MPIN",
        "How can I avoid banking fraud?",
        "Where can I find nearby ATMs?",
    ]
    for s in suggestions:
        if st.button(s, use_container_width=True, key=f"sug_{s[:20]}"):
            st.session_state.pending = s

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat cleared! What would you like to know? 😊"}
        ]
        st.rerun()

    st.markdown(
        f'<div class="tip">📚 {len(faqs)} helpful answers ready</div>',
        unsafe_allow_html=True,
    )

# ── Main area ───────────────────────────────────────────────
st.markdown(
    """
<div class="hero">
    <h1>SmartBank Assistant</h1>
    <p>Your 24/7 banking buddy — accounts, cards, transfers, loans & more</p>
</div>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([1.7, 1], gap="large")

with right:
    st.markdown(
        """
<div class="glass">
    <h3>✨ How I can help</h3>
    <p style="color:#94A3B8;font-size:14px;margin:0 0 10px;">
        Type a question in plain English. I’ll find the most helpful banking answer for you instantly.
    </p>
    <div class="tip">💡 Tip: Be specific — e.g. “lost debit card” works great</div>
    <div class="tip">🔒 Never share OTP, PIN or passwords here</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="glass">
    <h3>📌 Popular topics</h3>
    <span class="cat-chip">Accounts</span>
    <span class="cat-chip">Cards</span>
    <span class="cat-chip">Transfers</span>
    <span class="cat-chip">Loans</span>
    <span class="cat-chip">ATM</span>
    <span class="cat-chip">Security</span>
    <span class="cat-chip">Digital Banking</span>
    <span class="cat-chip">Payments</span>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="glass">
    <h3>📞 Need a human?</h3>
    <p style="color:#94A3B8;font-size:14px;margin:0;">
        Helpline: <strong style="color:#93C5FD;">0800-SMART-BANK</strong><br>
        Email: <strong style="color:#93C5FD;">support@smartbank.demo</strong><br>
        Available 24/7 for urgent card blocking
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

with left:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🏦" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])

# Chat input must stay OUTSIDE columns and always render
# (if skipped via `pending or chat_input`, the box disappears after quick questions)
typed = st.chat_input("Ask me anything about banking...")
user_query = st.session_state.pop("pending", None) or typed

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})

    greetings = {"hi", "hello", "hey", "salam", "assalamualaikum", "good morning", "good evening"}
    q_low = user_query.strip().lower()

    if q_low in greetings or q_low.rstrip("!") in greetings:
        answer = (
            "Hello! 👋 Welcome to **SmartBank**.\n\n"
            "Ask me about accounts, cards, transfers, loans, ATMs, or mobile banking — I'm happy to help!"
        )
    elif not is_bank_related(user_query):
        answer = (
            "I'm your **SmartBank** assistant, so I focus on banking topics only 🏦\n\n"
            "Try asking about:\n"
            "- Opening an account or checking statements\n"
            "- Card block, PIN reset, or limits\n"
            "- Money transfers & IBAN\n"
            "- Loans, EMI & repayments\n"
            "- ATM issues or mobile banking\n"
            "- Fraud safety tips"
        )
    else:
        match = get_answer(user_query, expanded_faqs, vectorizer, tfidf_matrix)
        if match:
            answer = f"{match['answer']}\n\n— *{match['category']}*"
        else:
            answer = (
                "Hmm, I couldn't find a close match for that 🤔\n\n"
                "Try rephrasing, or ask about:\n"
                "- Account opening / balance / statement\n"
                "- Card block, PIN, limits\n"
                "- IBFT transfer / IBAN\n"
                "- Loan installment / application\n"
                "- ATM cash dispute\n"
                "- Mobile banking / OTP issues\n\n"
                "Or tap a **Quick question** in the sidebar!"
            )

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()

st.markdown(
    '<div class="footer">© 2026 SmartBank Assistant · Friendly banking help, anytime</div>',
    unsafe_allow_html=True,
)
