import json
import os
import re
import time

import streamlit as st
from groq import Groq

st.set_page_config(page_title="EcoSip AI Content Studio", page_icon="🌿", layout="wide")

# ---------- Styling: forced high-contrast colours (readable on mobile + laptop) ----------
st.markdown(
    """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background:#F3F8F4 !important; }
[data-testid="stSidebar"] { background:#E4F0E7 !important; }
.stApp p, .stApp li, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp div, .stApp td, .stApp th, .stApp summary, [data-testid="stMarkdownContainer"] * { color:#10261B !important; }
input, textarea, [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] {
    background:#FFFFFF !important; color:#10261B !important; border-color:#7FA88C !important; }
[data-baseweb="popover"] *, [role="listbox"] * { background:#FFFFFF !important; color:#10261B !important; }
.stButton > button, .stDownloadButton > button { background:#1F7A4D !important; border:0; border-radius:10px;
    padding:.6rem 1.2rem; font-weight:700; }
.stButton > button *, .stDownloadButton > button * { color:#FFFFFF !important; }
button[data-baseweb="tab"] { background:#DCEBDF !important; border-radius:8px 8px 0 0; margin-right:4px; }
button[data-baseweb="tab"][aria-selected="true"] { background:#1F7A4D !important; }
button[data-baseweb="tab"][aria-selected="true"] * { color:#FFFFFF !important; }
[data-testid="stVerticalBlockBorderWrapper"] { background:#FFFFFF; border-radius:14px; }
.hero { background:linear-gradient(135deg,#1F7A4D,#2E9E6B); padding:1.4rem 1.6rem; border-radius:16px; margin-bottom:1rem; }
.hero, .hero * { color:#FFFFFF !important; }
.hero h1 { margin:0; font-size:1.8rem; } .hero p { margin:.3rem 0 0; }
.badge { display:inline-block; padding:.2rem .7rem; border-radius:99px; background:#FFE9A8; font-weight:700; }
.badge, .badge * { color:#5A4300 !important; }
table.sc { width:100%; border-collapse:collapse; background:#FFFFFF; }
table.sc th { background:#1F7A4D; padding:8px; text-align:left; }
table.sc th, table.sc th * { color:#FFFFFF !important; }
table.sc td { padding:8px; border-bottom:1px solid #CFE3D5; }
.tablewrap { overflow-x:auto; }
@media (max-width:640px){ .hero h1{font-size:1.35rem;} }
</style>
""",
    unsafe_allow_html=True,
)

MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"]
CRITERIA = ["clarity", "persuasiveness", "brand_voice", "engagement", "platform_fit"]
CONTENT = {"blog": "Blog Post", "description": "Product Description", "social": "Social Media Captions"}
SYSTEM = (
    "You are a senior brand copywriter for sustainable consumer products. Write original, vivid, "
    "honest copy. Never invent certifications, statistics or prices that were not provided. Output "
    "clean Markdown only, with no preamble."
)


# ---------- Helpers ----------
def get_default_key():
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            key = ""
    return key


def call_llm(client, model, user, temperature=0.7, max_tokens=1400, json_mode=False, system=SYSTEM):
    last_err = None
    for attempt in range(3):
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            out = client.chat.completions.create(**kwargs)
            text = (out.choices[0].message.content or "").strip()
            if not text:
                raise ValueError("Empty response from model")
            return text
        except Exception as e:  # network / rate-limit / model errors
            last_err = e
            if json_mode and attempt == 1:
                json_mode = False
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Groq request failed: {last_err}")


def build_brief(p):
    return (
        f"Brand: {p['brand']}\nProduct: {p['product']}\nKey features: {p['features']}\n"
        f"Target audience: {p['audience']}\nTone of voice: {p['tone']}\nCall to action: {p['cta']}"
    )


def prompts(p):
    brief = build_brief(p)
    plats = ", ".join(p["platforms"]) or "Instagram, LinkedIn, X"
    return {
        "blog": f"{brief}\n\nWrite an SEO-friendly blog post (500-650 words) with a catchy H1 title, a hook intro, "
                f"3 H2 sections, a short FAQ-style closing and a clear call to action.",
        "description": f"{brief}\n\nWrite a product description for a store page: a headline, a 70-100 word "
                       f"persuasive paragraph, then 5 benefit-led bullet points.",
        "social": f"{brief}\n\nWrite social captions for these platforms: {plats}. For each give 2 caption options "
                  f"with platform-appropriate length, emojis and 3-5 hashtags. Use the platform name as an H3 heading.",
    }


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {}
    return {}


def to_score(v):
    try:
        return max(1.0, min(10.0, float(v)))
    except Exception:
        return 5.0


def stats(text):
    words = len(re.findall(r"\w+", text))
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    return words, round(words / sentences, 1)


def judge(client, model, p, outputs):
    payload = {k: {"A": outputs[k]["A"], "B": outputs[k]["B"]} for k in CONTENT}
    ask = (
        "You are a strict marketing evaluator. For each content type (blog, description, social) compare "
        "version A and version B for this brief:\n" + build_brief(p) +
        f"\n\nScore each version 1-10 on: {', '.join(CRITERIA)}. Respond ONLY with JSON shaped as "
        '{"blog":{"A":{criteria...},"B":{criteria...},"reason":"one sentence"}, "description":{...}, "social":{...}}.'
        "\n\nCONTENT:\n" + json.dumps(payload)[:14000]
    )
    raw = call_llm(client, model, ask, temperature=0.1, max_tokens=1200, json_mode=True,
                   system="You are an objective marketing evaluator who outputs valid JSON only.")
    data = parse_json(raw)
    result = {}
    for k in CONTENT:
        block = data.get(k, {}) if isinstance(data, dict) else {}
        entry = {"reason": str(block.get("reason", "Scored on the five criteria below."))}
        for v in "AB":
            sc = block.get(v, {}) if isinstance(block, dict) else {}
            entry[v] = {c: to_score(sc.get(c)) for c in CRITERIA}
            entry[v + "_total"] = round(sum(entry[v].values()), 1)
        entry["winner"] = "A" if entry["A_total"] >= entry["B_total"] else "B"
        result[k] = entry
    return result


def score_table(entry):
    rows = "".join(
        f"<tr><td>{c.replace('_', ' ').title()}</td><td>{entry['A'][c]:.0f}</td><td>{entry['B'][c]:.0f}</td></tr>"
        for c in CRITERIA
    )
    rows += f"<tr><td><b>Total (max 50)</b></td><td><b>{entry['A_total']}</b></td><td><b>{entry['B_total']}</b></td></tr>"
    return f"<div class='tablewrap'><table class='sc'><tr><th>Criteria</th><th>Version A</th><th>Version B</th></tr>{rows}</table></div>"


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    api_key = st.text_input("Groq API key", value=get_default_key(), type="password",
                            help="Free key: console.groq.com/keys")
    model_a = st.selectbox("Model for Version A", MODELS, index=0)
    model_b = st.selectbox("Model for Version B", MODELS, index=1)
    judge_model = st.selectbox("Judge / strategist model", MODELS, index=0)
    temp_a = st.slider("Creativity – Version A", 0.1, 1.2, 0.5, 0.1)
    temp_b = st.slider("Creativity – Version B", 0.1, 1.2, 0.9, 0.1)

# ---------- Header + brief ----------
st.markdown(
    "<div class='hero'><h1>🌿 EcoSip AI Content Studio</h1>"
    "<p>Generate, compare and pick the best promo content for your eco-friendly water bottle.</p></div>",
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown("#### 📝 Product brief")
    c1, c2 = st.columns(2)
    brand = c1.text_input("Brand name", "EcoSip")
    product = c2.text_input("Product name", "EcoSip Steel Bottle 750ml")
    features = st.text_area(
        "Key features",
        "Double-wall vacuum insulated stainless steel, keeps drinks cold 24h and hot 12h, BPA-free, "
        "leak-proof lid, made with recycled steel, plastic-free packaging",
        height=100,
    )
    c3, c4 = st.columns(2)
    audience = c3.text_input("Target audience", "Eco-conscious students and young professionals, 18-35")
    tone = c4.selectbox("Tone", ["Friendly & inspiring", "Playful & witty", "Professional & trustworthy", "Bold & energetic"])
    cta = st.text_input("Call to action", "Shop now and get 10% off your first bottle")
    platforms = st.multiselect("Social platforms", ["Instagram", "LinkedIn", "X (Twitter)", "Facebook", "TikTok"],
                               default=["Instagram", "LinkedIn", "X (Twitter)"])
    go = st.button("🚀 Generate, compare & recommend", use_container_width=True)

# ---------- Pipeline ----------
if go:
    if not api_key.strip():
        st.error("Please enter your Groq API key in the sidebar (⚙️ Settings).")
    elif not brand.strip() or not product.strip() or not features.strip():
        st.error("Brand, product and key features are required.")
    else:
        params = dict(brand=brand, product=product, features=features, audience=audience,
                      tone=tone, cta=cta, platforms=platforms)
        try:
            client = Groq(api_key=api_key.strip())
            pr = prompts(params)
            outputs = {k: {} for k in CONTENT}
            bar = st.progress(0, text="Starting…")
            steps = len(CONTENT) * 2 + 2
            n = 0
            for k in CONTENT:
                for v, (m, t) in {"A": (model_a, temp_a), "B": (model_b, temp_b)}.items():
                    bar.progress(n / steps, text=f"Writing {CONTENT[k]} – Version {v}…")
                    outputs[k][v] = call_llm(client, m, pr[k], temperature=t)
                    n += 1
            bar.progress(n / steps, text="Judging versions…")
            scores = judge(client, judge_model, params, outputs)
            n += 1
            bar.progress(n / steps, text="Building recommendations…")
            winners = "\n\n".join(f"### {CONTENT[k]} (winner: {scores[k]['winner']})\n{outputs[k][scores[k]['winner']]}" for k in CONTENT)
            recs = call_llm(
                client, judge_model,
                f"{build_brief(params)}\n\nThese are the selected marketing assets:\n{winners[:9000]}\n\n"
                "Give recommendations to improve audience engagement as Markdown with these sections: "
                "1) Quick wins (5 bullets), 2) A/B tests to run (4 bullets with hypothesis), 3) Platform-specific tips, "
                "4) Content calendar for 2 weeks (table), 5) KPIs to track. Be specific and practical.",
                temperature=0.5, max_tokens=1600,
            )
            bar.progress(1.0, text="Done ✅")
            st.session_state["result"] = dict(outputs=outputs, scores=scores, recs=recs)
        except Exception as e:
            st.error(f"Something went wrong: {e}. Check your API key, model choice and internet connection, then retry.")

# ---------- Results ----------
res = st.session_state.get("result")
if res:
    t1, t2, t3, t4 = st.tabs(["✍️ Generated", "⚖️ Compare", "🏆 Final picks", "📈 Engagement"])
    outs, scores = res["outputs"], res["scores"]

    with t1:
        for k, label in CONTENT.items():
            st.markdown(f"#### {label}")
            ca, cb = st.columns(2)
            for col, v in ((ca, "A"), (cb, "B")):
                with col.container(border=True):
                    w, asl = stats(outs[k][v])
                    st.markdown(f"**Version {v}** · {w} words · {asl} words/sentence")
                    st.markdown(outs[k][v])

    with t2:
        for k, label in CONTENT.items():
            with st.container(border=True):
                st.markdown(f"#### {label} &nbsp; <span class='badge'>Winner: Version {scores[k]['winner']}</span>",
                            unsafe_allow_html=True)
                st.markdown(f"**Why:** {scores[k]['reason']}")
                st.markdown(score_table(scores[k]), unsafe_allow_html=True)

    with t3:
        export = "# Final Marketing Content\n\n"
        for k, label in CONTENT.items():
            w = scores[k]["winner"]
            with st.container(border=True):
                st.markdown(f"#### ✅ {label} — Version {w}")
                st.markdown(outs[k][w])
            export += f"## {label}\n\n{outs[k][w]}\n\n"
        st.download_button("⬇️ Download final content (.md)", export, file_name="final_marketing_content.md",
                           mime="text/markdown", use_container_width=True)

    with t4:
        with st.container(border=True):
            st.markdown(res["recs"])
        st.download_button("⬇️ Download recommendations (.md)", res["recs"], file_name="engagement_recommendations.md",
                           mime="text/markdown", use_container_width=True)
else:
    st.info("Fill in the brief and press **Generate** to see results. Your Groq key stays in this session only.")
