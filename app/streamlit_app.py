"""
Detektor Mashtrimi — Streamlit app
Identifikon mesazhe phishing/scam ne shqip dhe anglisht.
Run: streamlit run app/streamlit_app.py
"""

import os
import sys
import joblib
import numpy as np
import streamlit as st

# ── resolve project root regardless of cwd ──────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE     = os.path.abspath(os.path.join(APP_DIR, '..'))
SRC      = os.path.join(BASE, 'src')
sys.path.insert(0, SRC)

from features import extract_features   # noqa: E402  (after path fix)
from preprocess import clean_text       # noqa: E402

MODEL_PATH = os.path.join(BASE, 'models', 'phishing_model.pkl')


# ── model loading ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Duke ngarkuar modelin...")
def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact['model']


# ── sidebar examples ─────────────────────────────────────────────────────────

EXAMPLES = [
    {
        'key':   'ex_al_bank',
        'label': '🇦🇱 Mashtrim bankar',
        'badge': 'spam',
        'text':  (
            'LAJM URGJENT: Llogaria juaj bankare eshte bllokuar. '
            'Klikoni kete link per te verifikuar te dhenat tuaja: '
            'http://raiffeisen-al.verify-now.xyz'
        ),
    },
    {
        'key':   'ex_al_lottery',
        'label': '🇦🇱 Mashtrim lotarie',
        'badge': 'spam',
        'text':  (
            'URIME! Keni fituar 500,000 EURO ne shorteun nderkombetar. '
            'Dergo emrin dhe numrin tuaj te llogarise bankare ne '
            '+355671234567 per te marre cmimin menjehere!'
        ),
    },
    {
        'key':   'ex_en_spam',
        'label': '🇬🇧 Spam anglisht',
        'badge': 'spam',
        'text':  (
            'WINNER!! As a valued network customer you have been selected '
            'to receive a £900 prize reward! To claim call 09061701461. '
            'Claim code KL341. Valid 12 hours only.'
        ),
    },
    {
        'key':   'ex_al_ham',
        'label': '🇦🇱 Mesazh normal',
        'badge': 'ham',
        'text':  'Nesër kemi mbledhje ne ora 10:00. Mos harro te sjellesh dokumentet.',
    },
    {
        'key':   'ex_en_ham',
        'label': '🇬🇧 Mesazh normal',
        'badge': 'ham',
        'text':  "I'm on my way home. Do you need anything from the store?",
    },
]


# ── security-feature descriptions (Albanian) ─────────────────────────────────
#   Each entry maps to extract_features() index order:
#   [0] has_url  [1] has_suspicious_tld  [2] num_digits
#   [3] text_length  [4] urgency_score  [5] has_money_symbol

SECURITY_CHECKS = [
    {
        'idx':       0,
        'threshold': 0.5,
        'label':     '🔗 U gjet URL ose link i dyshimtë',
        'detail':    'Mesazhet legjitime rrallë kërkojnë të klikosh lidhje të jashtme.',
    },
    {
        'idx':       1,
        'threshold': 0.5,
        'label':     '⚠️ Domain me prapashtesë të rrezikshme',
        'detail':    'Prapashtesa si .tk .ml .xyz .gq përdoren shpesh për faqe mashtruese.',
    },
    {
        'idx':       2,
        'threshold': 6,      # more than 6 digits is suspicious
        'label':     '🔢 Numër i lartë shifrave (numra telefoni / shumash)',
        'detail':    'Shumë numra mund të tregojnë numër telefoni falas ose shumë parash.',
    },
    {
        'idx':       4,
        'threshold': 0.5,
        'label':     '⏰ Gjuhë urgjente ose joshëse',
        'detail':    'Fjalë si "tani", "menjehere", "fito", "klikoni", "win", "free" janë tipike.',
    },
    {
        'idx':       5,
        'threshold': 0.5,
        'label':     '💰 U gjetën simbole ose terma monetarë',
        'detail':    'Premtime parash (€ $ £ EUR USD) janë shenjë klasike mashtrimi.',
    },
]


def get_triggered(text: str) -> list[dict]:
    feats = extract_features(text)
    return [c for c in SECURITY_CHECKS if feats[c['idx']] > c['threshold']]


def run_analysis(text: str) -> dict:
    model   = load_model()
    cleaned = clean_text(text)
    proba   = model.predict_proba([cleaned])[0]   # [p_ham, p_spam]
    spam_p  = float(proba[1])
    return {
        'is_spam':   spam_p >= 0.5,
        'spam_prob': spam_p,
        'triggered': get_triggered(text),
    }


# ── page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Detektor Mashtrimi",
    page_icon="🛡️",
    layout="centered",
)

st.markdown("""
<style>
/* ─── verdict boxes ─────────────────────────────────────────── */
.verdict-scam {
    background: #fff0f0;
    border: 2px solid #dc3545;
    border-radius: 14px;
    padding: 22px 28px;
    text-align: center;
    margin-bottom: 18px;
}
.verdict-safe {
    background: #f0fff4;
    border: 2px solid #28a745;
    border-radius: 14px;
    padding: 22px 28px;
    text-align: center;
    margin-bottom: 18px;
}
.verdict-title-scam {
    font-size: 2.4rem;
    font-weight: 800;
    color: #dc3545;
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.verdict-title-safe {
    font-size: 2.4rem;
    font-weight: 800;
    color: #28a745;
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.verdict-pct {
    font-size: 1.05rem;
    color: #555;
}
/* ─── triggered-feature cards ─────────────────────────────────── */
.feat-card {
    background: #fffbea;
    border-left: 5px solid #ffc107;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 0.92rem;
    line-height: 1.5;
}
.feat-label { font-weight: 600; }
.feat-detail { color: #666; font-size: 0.85rem; }
/* ─── sidebar example badges ─────────────────────────────────── */
.badge-spam {
    background:#dc3545; color:#fff;
    border-radius:4px; padding:1px 6px;
    font-size:0.72rem; font-weight:700;
    vertical-align:middle; margin-left:4px;
}
.badge-ham {
    background:#28a745; color:#fff;
    border-radius:4px; padding:1px 6px;
    font-size:0.72rem; font-weight:700;
    vertical-align:middle; margin-left:4px;
}
</style>
""", unsafe_allow_html=True)


# ── session state init ───────────────────────────────────────────────────────

if 'input_text' not in st.session_state:
    st.session_state.input_text = ''


# ── sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📩 Shembuj të gatshëm")
    st.caption("Kliko një shembull për ta ngarkuar automatikisht.")
    st.markdown("---")

    for ex in EXAMPLES:
        badge_html = (
            '<span class="badge-spam">SPAM</span>'
            if ex['badge'] == 'spam'
            else '<span class="badge-ham">NORMAL</span>'
        )
        if st.button(ex['label'], key=ex['key'], use_container_width=True):
            st.session_state.input_text = ex['text']
            st.rerun()
        # show badge + short preview below button
        st.markdown(
            f"{badge_html} <small style='color:#888'>{ex['text'][:55]}…</small>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='margin-bottom:10px'></div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<small>**Modeli:** Logistic Regression<br>"
        "**Veçori:** TF-IDF (1-2 gram) + 6 sinjale sigurie<br>"
        "**Gjuhë:** 🇦🇱 Shqip · 🇬🇧 Anglisht</small>",
        unsafe_allow_html=True,
    )


# ── main area ────────────────────────────────────────────────────────────────

st.markdown("# 🛡️ Detektor Mashtrimi")
st.markdown(
    "Shkruaj ose ngjit një mesazh SMS / email dhe kliko **Analizo** "
    "për të parë nëse është mashtruese."
)
st.divider()

user_text = st.text_area(
    "✍️ Mesazhi për analizë:",
    value=st.session_state.input_text,
    height=155,
    placeholder="p.sh.  URIME! Keni fituar 500,000 Euro…",
    label_visibility="visible",
)

col_a, col_b, col_c = st.columns([3, 2, 3])
with col_b:
    analyze_btn = st.button("🔍  Analizo", type="primary", use_container_width=True)

# ── results ──────────────────────────────────────────────────────────────────

if analyze_btn:
    if not user_text.strip():
        st.warning("⚠️ Ju lutem shkruani ose ngjitni një mesazh para se të analizoni.")
    else:
        with st.spinner("Duke analizuar mesazhin…"):
            result = run_analysis(user_text)

        st.markdown("---")

        is_spam   = result['is_spam']
        spam_prob = result['spam_prob']
        triggered = result['triggered']

        # ── verdict box ──
        if is_spam:
            conf_pct = spam_prob * 100
            st.markdown(
                f'<div class="verdict-scam">'
                f'<div class="verdict-title-scam">⚠️ MASHTRIM</div>'
                f'<div class="verdict-pct">Besueshmëria: <strong>{conf_pct:.1f}%</strong>'
                f' probabilitet mashtrimi</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            conf_pct = (1 - spam_prob) * 100
            st.markdown(
                f'<div class="verdict-safe">'
                f'<div class="verdict-title-safe">✅ I SIGURT</div>'
                f'<div class="verdict-pct">Besueshmëria: <strong>{conf_pct:.1f}%</strong>'
                f' probabilitet mesazhi normal</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # ── risk gauge (progress bar) ──
        gauge_label = (
            f"Shkalla e rrezikut:  {spam_prob*100:.1f}% mashtrim"
        )
        st.progress(float(spam_prob), text=gauge_label)

        # ── triggered features ──
        st.markdown("<br>", unsafe_allow_html=True)
        if triggered:
            st.markdown("**🚨 Sinjale të dyshimta të identifikuara:**")
            for feat in triggered:
                st.markdown(
                    f'<div class="feat-card">'
                    f'<span class="feat-label">{feat["label"]}</span><br>'
                    f'<span class="feat-detail">{feat["detail"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            if is_spam:
                st.info(
                    "ℹ️ Mesazhi u klasifikua si mashtrim bazuar kryesisht "
                    "në modelin gjuhësor (TF-IDF) — nuk u gjetën sinjale "
                    "specifike sigurie."
                )
            else:
                st.success("✅ Asnjë sinjal specifik i dyshimtë nuk u gjet.")

        # ── collapsible debug panel ──
        with st.expander("🔎 Detaje teknike", expanded=False):
            feats = extract_features(user_text)
            feat_names_al = [
                'Ka URL/link',
                'TLD i dyshimtë',
                'Numër shifrave',
                'Gjatësia e tekstit',
                'Rezultat urgjence',
                'Ka simbol monetar',
            ]
            col1, col2 = st.columns(2)
            for i, (name_al, val) in enumerate(zip(feat_names_al, feats)):
                target_col = col1 if i % 2 == 0 else col2
                target_col.metric(label=name_al, value=int(val))
            st.markdown(
                f"**Probabilitet spam:** `{spam_prob:.4f}`  |  "
                f"**Probabilitet normal:** `{1 - spam_prob:.4f}`"
            )


# ── footer ───────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<small style='color:#aaa'>Projekt akademik — Bazat e Inteligjencës Artificiale · "
    "Modeli nuk zëvendëson gjykimin njerëzor.</small>",
    unsafe_allow_html=True,
)
