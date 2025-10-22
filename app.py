import os
import io
import re
import streamlit as st
from typing import List, Tuple, Dict

# Agent + Model + Tools
from phi.agent import Agent
from phi.model.groq import Groq
from phi.tools.serpapi_tools import SerpApiTools

# NLP + Scoring
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# File readers
from PyPDF2 import PdfReader
from docx import Document

# Charts
import plotly.graph_objs as go

# -------------------- Page Setup --------------------
st.set_page_config(page_title="AI Career Coach Agent", page_icon="🧭", layout="wide")
st.title("🧭 AI Career Coach Agent")
st.caption("Resume scoring • ATS optimization • Mock interviews • LinkedIn branding • Salary & career paths")

# -------------------- Secrets/Keys --------------------
groq_key = st.secrets.get("GROQ_API_KEY", "")
serp_key = st.secrets.get("SERPAPI_API_KEY", "")

os.environ["GROQ_API_KEY"] = groq_key
os.environ["SERPAPI_API_KEY"] = serp_key

with st.sidebar:
    st.subheader("Keys")
    st.success("✅ Groq key loaded" if groq_key else "⚠️ Groq key missing")


# -------------------- Sidebar Controls --------------------
st.sidebar.header("Coach Settings")
enable_search = st.sidebar.checkbox("Enable web search (SerpAPI)", value=False)
model_id = st.sidebar.selectbox("Groq model", ["llama-3.3-70b-versatile"], index=0)
tone = st.sidebar.selectbox("Default tone for outputs", ["Professional", "Friendly", "Crisp"], index=0)

# Build agent
coach_instructions = [
    "You are an elite career coach for students and early-career professionals.",
    "Be concise, structured, and actionable. Use bullet points & headings.",
    "When scoring resumes, focus on relevance to the JD, measurable impact, and keyword alignment.",
    "When generating LinkedIn summaries, keep it 3-5 crisp lines with a hook and key skills.",
    "For interview prep, mix behavioral + role-specific technical questions and provide STAR-form answers.",
    "Salary guidance is educational—avoid definitive claims; include ranges and factors."
]
tools = [SerpApiTools()] if enable_search else []
agent = Agent(name="CareerCoach",
              model=Groq(id=model_id),
              tools=tools,
              instructions=coach_instructions,
              markdown=True)

# -------------------- Utilities --------------------
@st.cache_resource(show_spinner=False)
def load_spacy():
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        return None

nlp = load_spacy()
if nlp is None:
    st.sidebar.error("spaCy model missing. Run in terminal:\n\npython -m spacy download en_core_web_sm")

def read_any_text(uploaded_file) -> str:
    if not uploaded_file:
        return ""
    name = uploaded_file.name.lower()
    data = uploaded_file.read()
    if name.endswith(".txt"):
        try:
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return data.decode("latin-1", errors="ignore")
    if name.endswith(".pdf"):
        text = []
        pdf = PdfReader(io.BytesIO(data))
        for page in pdf.pages:
            text.append(page.extract_text() or "")
        return "\n".join(text)
    if name.endswith(".docx"):
        with io.BytesIO(data) as mem:
            doc = Document(mem)
            return "\n".join([p.text for p in doc.paragraphs])
    # Fallback
    try:
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return str(data)

def normalize_text(t: str) -> str:
    t = re.sub(r"\s+", " ", t or "").strip()
    return t

def extract_keywords(text: str, topn: int = 30) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    if nlp:
        doc = nlp(text)
        # keep nouns, proper nouns; also named entities
        cand = [t.lemma_.lower() for t in doc
                if (t.pos_ in {"NOUN", "PROPN"} and not t.is_stop and t.is_alpha and len(t) > 2)]
        ents = [ent.text.lower() for ent in doc.ents if len(ent.text) > 2]
        tokens = list(set(cand + ents))
    else:
        tokens = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", text)]
    # TF-IDF to rank keywords within the single document (proxy)
    if not tokens:
        return []
    corpus = [" ".join(tokens)]
    vec = TfidfVectorizer(ngram_range=(1,2))
    X = vec.fit_transform(corpus)
    scores = zip(vec.get_feature_names_out(), X.toarray()[0])
    ranked = sorted(scores, key=lambda x: x[1], reverse=True)
    return [w for w,_ in ranked[:topn]]

def keyword_match(jd_keywords: List[str], resume_text: str) -> Tuple[float, List[str]]:
    resume_lc = resume_text.lower()
    present, missing = [], []
    for kw in jd_keywords:
        if kw and kw.lower() in resume_lc:
            present.append(kw)
        else:
            missing.append(kw)
    coverage = 0.0 if not jd_keywords else round(100.0 * len(present) / len(jd_keywords), 1)
    return coverage, missing

def similarity_score(resume_text: str, jd_text: str) -> float:
    resume_text, jd_text = normalize_text(resume_text), normalize_text(jd_text)
    if not resume_text or not jd_text:
        return 0.0
    vect = TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=1)
    X = vect.fit_transform([resume_text, jd_text])
    sim = cosine_similarity(X[0], X[1])[0][0]
    return round(sim * 100, 1)

def overall_score(coverage: float, sim: float) -> int:
    # simple blend: 60% JD keyword coverage, 40% textual similarity
    score = 0.6 * coverage + 0.4 * sim
    return int(round(score))

def bar_chart(labels: List[str], values: List[float], title: str):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=values, name=title))
    fig.update_layout(title=title, xaxis_title="", yaxis_title="", height=320, margin=dict(l=10,r=10,t=40,b=10))
    st.plotly_chart(fig, use_container_width=True)

# -------------------- Tabs/Sections --------------------
tab1, tab2, tab3, tab4 = st.tabs(["Resume Scoring (ATS)", "Mock Interview", "LinkedIn Summary", "Salary & Career Path"])

# ===== TAB 1: Resume Scoring =====
with tab1:
    st.subheader("📄 Resume Scoring & ATS Optimization")
    colL, colR = st.columns(2)
    with colL:
        resume_file = st.file_uploader("Upload Resume (.pdf/.docx/.txt)", type=["pdf","docx","txt"], key="resume")
        resume_text = read_any_text(resume_file)
    with colR:
        jd_file = st.file_uploader("Upload Job Description (.pdf/.docx/.txt)", type=["pdf","docx","txt"], key="jd")
        jd_text = read_any_text(jd_file)
        jd_text = jd_text or st.text_area("Or paste JD text here", height=180, placeholder="Paste role responsibilities, requirements, skills…")

    analyze = st.button("Analyze Resume vs JD")
    if analyze:
        if not resume_text or not jd_text:
            st.warning("Please provide both Resume and Job Description.")
        else:
            # 1) Extract keywords from JD
            jd_kws = extract_keywords(jd_text, topn=40)
            # 2) Coverage + Missing
            coverage, missing = keyword_match(jd_kws, resume_text)
            # 3) TF-IDF Cosine Similarity
            sim = similarity_score(resume_text, jd_text)
            # 4) Overall
            total = overall_score(coverage, sim)

            m1, m2, m3 = st.columns(3)
            m1.metric("Overall Fit (0-100)", f"{total}")
            m2.metric("JD Keyword Coverage", f"{coverage}%")
            m3.metric("Text Similarity", f"{sim}%")

            st.markdown("**Top Missing Keywords (prioritize adding to your bullets where true):**")
            st.write(", ".join(missing[:12]) if missing else "Great—no major missing keywords detected.")

            bar_chart(["Coverage", "Similarity", "Overall"], [coverage, sim, total], "ATS-Style Scorecard")

            # Suggestions from the agent
            prompt = f"""
            You are scoring a resume against a JD.
            JD text:\n{jd_text[:4000]}
            Resume text:\n{resume_text[:4000]}
            Missing keywords to address: {missing[:15]}
            Write 6-8 *actionable* resume improvement bullets.
            Use CAR style (Challenge–Action–Result) and quantify impact.
            Tone: {tone}.
            """
            with st.spinner("Generating improvement suggestions…"):
                res = agent.run(prompt)
            st.markdown(res.content if hasattr(res, "content") else str(res))

# ===== TAB 2: Mock Interview =====
with tab2:
    st.subheader("🧪 Mock Interview (Behavioral + Technical)")
    role = st.text_input("Target role (e.g., Data Analyst, Audit Associate, Product Manager)", "")
    seniority = st.selectbox("Level", ["Intern", "Entry", "Junior", "Mid", "Senior"], index=1)
    style = st.selectbox("Interview style", ["Behavioral", "Technical", "Mixed"], index=2)
    num_q = st.slider("Number of questions", 3, 20, 6)
    use_resume_ctx = st.checkbox("Use my resume as context (if uploaded in Tab 1)", value=True)

    run_mock = st.button("Generate Q&A Set")
    if run_mock:
        resume_ctx = resume_text if (use_resume_ctx and 'resume_text' in locals()) else ""
        prompt = f"""
        Generate {num_q} {style} interview questions for a {seniority} {role}.
        Use concise wording; then provide model STAR-form answers.
        If resume context is given, tailor questions accordingly.
        Resume context (optional): {resume_ctx[:3000]}
        Tone: {tone}. Avoid fluff; keep answers tight and specific.
        """
        with st.spinner("Preparing mock interview…"):
            res = agent.run(prompt)
        st.markdown(res.content if hasattr(res, "content") else str(res))

# ===== TAB 3: LinkedIn Summary =====
with tab3:
    st.subheader("🔗 LinkedIn Summary Generator")
    target_title = st.text_input("Target headline (e.g., MBA | Data Analytics | FinTech)", "")
    core_skills = st.text_input("Core skills (comma separated)", "SQL, Python, Power BI, Financial Modeling")
    achievements = st.text_area("Key achievements (1–3 short lines)", "")
    use_resume_for_summary = st.checkbox("Use Resume context (if uploaded)", value=True)

    gen_li = st.button("Generate Summary")
    if gen_li:
        resume_ctx = resume_text if (use_resume_for_summary and 'resume_text' in locals()) else ""
        prompt = f"""
        Write a 3–5 line LinkedIn 'About' summary with a strong hook and keywords.
        Target headline: {target_title}
        Core skills: {core_skills}
        Achievements: {achievements}
        Resume context (optional): {resume_ctx[:2500]}
        Tone: {tone}. Keep it crisp, first-person, and ATS-friendly.
        Include 4–6 relevant hashtags at the end.
        """
        with st.spinner("Crafting your LinkedIn summary…"):
            res = agent.run(prompt)
        st.markdown(res.content if hasattr(res, "content") else str(res))

# ===== TAB 4: Salary & Career Path =====
with tab4:
    st.subheader("💰 Salary Insights & Career Path (Educational)")
    role2 = st.text_input("Role", "Data Analyst")
    location = st.text_input("Location", "Bengaluru, IN")
    industry = st.text_input("Industry (optional)", "Consulting")
    include_search = st.checkbox("Use web search for ranges (SerpAPI)", value=False and bool(serp_key))

    go_btn = st.button("Generate Guidance")
    if go_btn:
        prompt = f"""
        Provide an educational salary range (entry/mid/senior) for {role2} in {location}, industry={industry}.
        Explain factors impacting comp (company size, skills, certifications, negotiation).
        Outline a 2–3 year growth path (skills, certifications, portfolio).
        If ranges are unknown, provide reasonable generic ranges and disclaimers.
        Tone: {tone}. Use bullets and short paragraphs.
        """
        if include_search and serp_key:
            agent.tools = [SerpApiTools()]
        else:
            agent.tools = []
        with st.spinner("Generating guidance…"):
            res = agent.run(prompt)
        st.markdown(res.content if hasattr(res, "content") else str(res))
