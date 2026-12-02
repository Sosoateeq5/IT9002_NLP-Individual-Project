"""Banking Support Intent Router — Streamlit dashboard for the IT9002 NLP project (Sara Jasim Alsubait, 202609202).

Run from the repository folder:   streamlit run app/app.py
The project folder (data/, results/, figures/, models/) is found automatically; see find_project_dir().
"""
import json, os, re, time, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Banking Support Intent Router", page_icon="🏦", layout="wide")


# ----------------------------------------------------------------------------- locating the project files
def find_project_dir():
    # 1) an explicit setting, 2) next to the app (repository layout), 3) Downloads, 4) Google Drive for desktop
    candidates = [Path(os.environ["IT9002_PROJECT"])] if "IT9002_PROJECT" in os.environ else []
    here = Path(__file__).resolve().parent
    candidates += [here.parent, here.parent / "IT9002_Project", Path.home() / "Downloads" / "IT9002_Project"]
    candidates += sorted(Path.home().glob("Library/CloudStorage/GoogleDrive-*/My Drive/IT9002_Project"))
    for path in candidates:
        if (path / "results").exists():
            return path
    return candidates[0] if candidates else here.parent


PROJECT = find_project_dir()
DATA, RESULTS, FIGURES, MODELS = (PROJECT / d for d in ("data", "results", "figures", "models"))


def read_csv(name, **kwargs):
    path = RESULTS / name
    return pd.read_csv(path, **kwargs) if path.exists() else None


# ----------------------------------------------------------------------------- Part A preprocessing (copied exactly)
PLACEHOLDERS = {"_num_", "_cur_"}
CONTRACTIONS = [(r"\bcan't\b", "can not"), (r"\bwon't\b", "will not"), (r"\bshan't\b", "shall not"),
                (r"n't\b", " not"), (r"'m\b", " am"), (r"'re\b", " are"), (r"'ve\b", " have"),
                (r"'ll\b", " will"), (r"'d\b", " would")]
CURRENCY = r"[£$€¥]"
NUMBER = r"\d+(?:[.,]\d+)*"


@st.cache_resource
def text_tools():
    import nltk
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        nlp = None
    return nltk.word_tokenize, nlp


def preprocess(text, reduce=None):
    word_tokenize, nlp = text_tools()
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    for pattern, replacement in CONTRACTIONS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    text = re.sub(NUMBER, " _num_ ", re.sub(CURRENCY, " _cur_ ", text.lower()))
    tokens = [t for t in word_tokenize(text) if t.isalpha() or t in PLACEHOLDERS]
    if reduce == "lemma" and tokens:
        if nlp is None:
            raise RuntimeError("this model needs spaCy lemmas: run `pip install spacy` and "
                               "`python -m spacy download en_core_web_sm`, or choose the Linear SVM")
        from spacy.tokens import Doc
        doc = nlp(Doc(nlp.vocab, words=tokens))
        tokens = [t.text if t.text in PLACEHOLDERS else t.lemma_.lower() for t in doc]
    elif reduce == "stem":
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
        tokens = [t if t in PLACEHOLDERS else stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


# ----------------------------------------------------------------------------- models
@st.cache_resource
def load_bert():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    path = MODELS / "bert_finetuned"
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(device).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return tokenizer, model, labels, device


@st.cache_resource
def load_classical(name):
    import joblib
    return joblib.load(MODELS / name)


def predict_bert(text):
    import torch
    tokenizer, model, labels, device = load_bert()
    with torch.no_grad():
        batch = tokenizer(text, truncation=True, max_length=64, return_tensors="pt").to(device)
        logits = model(**batch).logits[0].float().cpu()
    probs = torch.softmax(logits, dim=-1).numpy()
    return labels, probs, float(torch.logsumexp(logits, dim=-1))


def predict_classical(name, text):
    parts = load_classical(name)
    reduce = parts["features"]["reduce"]
    X = parts["vectorizer"].transform([preprocess(text, None if reduce == "none" else reduce)])
    model = parts["model"]
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[0]
    else:                                                    # Linear SVM: softmax of the decision scores
        z = model.decision_function(X)[0]
        scores = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    return list(model.classes_), scores


# ----------------------------------------------------------------------------- business areas from Task 2
@st.cache_data
def intent_to_area():
    groups = read_csv("task2_intents_per_topic.csv")
    mapping = {}
    if groups is not None:
        column = [c for c in groups.columns if c.startswith("intents")][0]
        for _, row in groups.iterrows():
            for intent, share in re.findall(r"(\S+) \((\d+)%\)", str(row[column])):
                mapping[intent] = (row["topic name"], int(share))
    return mapping


@st.cache_data
def settings():
    summary = RESULTS / "partf_summary.json"
    thresholds = json.loads(summary.read_text())["thresholds"] if summary.exists() else {"energy": 6.9332}
    return thresholds


# ----------------------------------------------------------------------------- optional: the prompted LLM
OLLAMA = "http://localhost:11434"


def llm_available():
    try:
        import requests
        return requests.get(f"{OLLAMA}/api/tags", timeout=1).ok
    except Exception:
        return False


@st.cache_data
def llm_prompt(labels):
    # Rebuilds prompt V3 exactly as in the LLM notebook (one random training example per intent, seed 42)
    split = pd.read_csv(DATA / "banking77_split.csv")
    train = split[split["split"] == "train"]
    label_list = "\n".join(labels)
    examples = train.groupby("label", group_keys=False).sample(n=1, random_state=42).sort_values("label")
    block = "\n".join(f"Message: {r.text}\nIntent: {r.label}" for r in examples.itertuples())
    return (f"""You are the message-routing system of a bank's customer support team.
Your job is to read one customer message and choose the single intent that best describes what the customer wants.

The 77 possible intents are:
{label_list}

Rules:
- Reply with exactly one intent name from the list, written exactly as it appears in the list.
- Do not explain, do not add punctuation, quotes or any other words.
- If several intents seem possible, choose the most specific one (for example, prefer "pending_top_up" over "top_up_failed" when the customer says the top-up is still waiting).

Here is one example message for each intent:
{block}""")


def ask_llm(text, labels):
    import requests
    model = json.loads((RESULTS / "llm_summary.json").read_text())["model"] if (RESULTS / "llm_summary.json").exists() \
        else "qwen2.5:7b-instruct-q8_0"
    start = time.perf_counter()
    reply = requests.post(f"{OLLAMA}/api/chat", timeout=120, json={
        "model": model, "stream": False, "options": {"temperature": 0, "seed": 42, "num_predict": 24, "num_ctx": 6144},
        "messages": [{"role": "system", "content": llm_prompt(tuple(labels))}, {"role": "user", "content": text}]}).json()
    return reply["message"]["content"].strip(), (time.perf_counter() - start) * 1000, model


# ============================================================================= page
st.title("🏦 Banking Support Intent Router")
st.caption("IT9002 Natural Language Processing project · Sara Jasim Alsubait (202609202) · "
           "Banking77 intent classification, topic modeling, prompted LLM and out-of-scope detection")

if not (RESULTS).exists():
    st.error(f"Project folder not found (looked in {PROJECT}). Set the IT9002_PROJECT environment variable "
             "to the folder that contains data/, results/, figures/ and models/.")
    st.stop()

tab_route, tab_compare, tab_topics, tab_oos, tab_data = st.tabs(
    ["Route a message", "Model comparison", "Topics (Task 2)", "Out-of-scope & latency", "Dataset"])

# ----------------------------------------------------------------------------- tab 1: route a message
with tab_route:
    st.subheader("Route a customer message")
    st.write("Type a message as a customer would write it. The model predicts the intent, the business area it "
             "belongs to (from the Task 2 topics), and whether the message is outside the bank's 77 intents.")
    examples = ["My card still hasn't arrived after two weeks.", "Why was I charged a fee for withdrawing cash?",
                "I think someone has used my card without permission.", "How do I change my PIN?",
                "What's the exchange rate for euros today?", "What's the weather like in Paris tomorrow?"]
    choice = st.selectbox("Example messages (or type your own below)", ["—"] + examples)
    text = st.text_area("Customer message", value="" if choice == "—" else choice, height=90)

    available = {}
    if (MODELS / "bert_finetuned" / "config.json").exists():
        available["BERT (fine-tuned) — best model"] = "bert"
    for file, name in (("logistic_regression.joblib", "TF-IDF + Logistic Regression"),
                       ("linear_svm.joblib", "TF-IDF + Linear SVM")):
        if (MODELS / file).exists():
            available[name] = file
    if not available:
        st.warning(f"No saved models found in {MODELS}. Copy the models folder from Google Drive.")
    col_model, col_llm = st.columns([2, 1])
    model_name = col_model.radio("Model", list(available), horizontal=True) if available else None
    use_llm = col_llm.checkbox("Also ask the prompted LLM (Qwen2.5-7B, needs Ollama running)", value=False)

    if st.button("Route message", type="primary", disabled=not (text.strip() and model_name)):
        key = available[model_name]
        try:
            start = time.perf_counter()
            if key == "bert":
                labels, probs, energy = predict_bert(text)
            else:
                labels, probs = predict_classical(key, text)
                energy = None
            elapsed = (time.perf_counter() - start) * 1000
        except Exception as error:                       # for example, spaCy or torch not installed
            st.error(f"{model_name} could not run: {type(error).__name__}: {error}")
            st.stop()

        order = np.argsort(probs)[::-1]
        intent, confidence = labels[order[0]], float(probs[order[0]])
        threshold = settings().get("energy", 6.9332)
        out_of_scope = energy is not None and energy < threshold

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted intent", intent.replace("_", " "))
        c2.metric("Confidence", f"{confidence:.1%}")
        area = intent_to_area().get(intent)
        c3.metric("Route to", "General queue (out of scope)" if out_of_scope else (area[0] if area else "—"),
                  help="Business area = the Task 2 topic in which most messages of this intent fall")
        c4.metric("Response time", f"{elapsed:.0f} ms")

        if out_of_scope:
            st.error(f"⚠️ **Out of scope:** energy score {energy:.2f} is below the threshold {threshold:.2f} "
                     "(Part F). This message does not look like any of the 77 banking intents: send it to a "
                     "general queue or a human agent instead of a banking team.")
            msp_threshold = settings().get("msp")
            if msp_threshold and confidence >= msp_threshold:
                st.caption(f"Note: the softmax confidence ({confidence:.1%}) is above its own threshold "
                           f"({msp_threshold:.1%}), so the simpler confidence rule would have accepted this message. "
                           "The energy score, which uses all 77 output scores, catches it (Part F).")
        elif energy is not None:
            st.success(f"✅ In scope (energy score {energy:.2f} ≥ threshold {threshold:.2f}): route to "
                       f"**{area[0] if area else 'the matching team'}** as **{intent}**.")
        else:
            st.info("Out-of-scope detection uses BERT's energy score; select BERT to see it.")

        top = pd.DataFrame({"intent": [labels[i] for i in order[:3]], "probability": [float(probs[i]) for i in order[:3]]})
        st.write("**Top 3 intents**")
        st.bar_chart(top.set_index("intent"), horizontal=True, height=180)

        if use_llm:
            if llm_available():
                with st.spinner("Asking Qwen2.5-7B-Instruct (prompt V3)..."):
                    raw, ms, model = ask_llm(text, labels)
                verdict = "agrees" if raw == intent else "disagrees"
                st.info(f"**Prompted LLM ({model}, prompt V3):** `{raw}` — {ms:.0f} ms. It {verdict} with {model_name}.")
            else:
                st.warning("Ollama is not running on this computer, so the LLM cannot be asked. "
                           "Open the Ollama app and try again.")

# ----------------------------------------------------------------------------- tab 2: model comparison
with tab_compare:
    st.subheader("Task 1: all models on the same 3,080 test messages")
    table = read_csv("task1_comparison_table_final.csv", index_col="model")
    if table is None:
        table = read_csv("task1_test_results_all.csv", index_col="model")
    if table is not None:
        cols = [c for c in ["test_accuracy", "test_macro_f1", "test_weighted_f1", "train_seconds",
                            "predict_seconds_per_1000"] if c in table.columns]
        styled = (table[cols].style
                  .format("{:.4f}", subset=[c for c in cols if c.startswith("test")])
                  .format("{:.2f}", subset=[c for c in cols if not c.startswith("test")], na_rep="–")
                  .highlight_max(subset=["test_macro_f1"],
                                 props="background-color: #cfe8d6; color: black; font-weight: bold"))
        st.dataframe(styled, use_container_width=True)
        st.bar_chart(table["test_macro_f1"].sort_values(), horizontal=True, height=260)
        st.caption("Objectives O1/O2: accuracy and macro F1 ≥ 0.90 — met by the fine-tuned BERT only.")
    figures = sorted(FIGURES.glob("fig*confusion*.png"))
    if figures:
        st.write("**Confusion matrices** (rows = true intent, columns = predicted intent)")
        for column, figure in zip(st.columns(len(figures)), figures):
            column.image(str(figure), caption=figure.stem, use_container_width=True)
    few = read_csv("few_shot_results.csv")
    if few is not None:
        st.write("**Few-shot experiment** (tutor feedback): accuracy with k labelled examples per intent")
        st.dataframe(few, use_container_width=True)

# ----------------------------------------------------------------------------- tab 3: topics
with tab_topics:
    st.subheader("Task 2: themes found without labels (NMF, 10 topics)")
    topics = read_csv("task2_topics.csv")
    if topics is not None:
        st.dataframe(topics, use_container_width=True)
    summary = RESULTS / "task2_summary.json"
    if summary.exists():
        s = json.loads(summary.read_text())
        c1, c2, c3 = st.columns(3)
        c1.metric("Selected model", f"{s['model']}, k = {s['k']}")
        c2.metric("Coherence (c_v)", f"{s['c_v']:.3f}", help="Objective O4 was c_v ≥ 0.50")
        c3.metric("Intent concentration (test)", f"{s['test']['intent_concentration']:.2f}",
                  delta=f"{s['test']['intent_concentration'] - s['random']['intent_concentration']:+.2f} vs random")
    for name in ("fig11_topics_vs_intents.png", "fig10_topic_coherence.png"):
        if (FIGURES / name).exists():
            st.image(str(FIGURES / name), use_container_width=True)
    groups = read_csv("task2_intents_per_topic.csv")
    if groups is not None:
        st.write("**Intents that fall mainly in each topic**")
        st.dataframe(groups, use_container_width=True)

# ----------------------------------------------------------------------------- tab 4: out-of-scope and latency
with tab_oos:
    st.subheader("Part F: recognising messages outside the 77 intents (CLINC150 out-of-scope)")
    oos = read_csv("partf_oos_results.csv", index_col="method")
    if oos is not None:
        st.dataframe(oos, use_container_width=True)
    for column, name in zip(st.columns(2), ("fig13_oos_score_distributions.png", "fig14_oos_roc.png")):
        if (FIGURES / name).exists():
            column.image(str(FIGURES / name), use_container_width=True)
    latency = read_csv("partf_latency.csv")
    if latency is not None:
        st.write("**Latency for one message at a time** (200 test messages)")
        st.dataframe(latency, use_container_width=True)

# ----------------------------------------------------------------------------- tab 5: dataset
with tab_data:
    st.subheader("Banking77 (PolyAI, CC BY 4.0)")
    split_path = DATA / "banking77_split.csv"
    if split_path.exists():
        split = pd.read_csv(split_path)
        c1, c2, c3 = st.columns(3)
        for column, name in zip((c1, c2, c3), ("train", "validation", "test")):
            column.metric(f"{name.title()} messages", f"{(split['split'] == name).sum():,}")
        st.bar_chart(split[split["split"] == "train"]["label"].value_counts().sort_values(), height=300)
        intent = st.selectbox("Show example messages for an intent", sorted(split["label"].unique()))
        st.table(split[(split["label"] == intent) & (split["split"] == "train")].head(8)[["text"]])
    st.caption("Source: https://huggingface.co/datasets/PolyAI/banking77 · Casanueva et al. (2020)")
