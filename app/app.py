"""Streamlit app: hoax detection and news topic classification (Final Project Data Mining, group 3).
Run from the app folder:  streamlit run app.py   (the models come from fp_v4.ipynb, section 6)."""
import json
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

import predictor as P

ART = P.ART
RED, BLUE, GREY, DARK = "#D1603D", "#4C72B0", "#A8A8A8", "#2F3E5C"  # same colours as the notebook charts
TASKS = {"label": "Deteksi hoaks", "topic": "Klasifikasi topik"}
SCENARIOS = {"S1": "Baseline TF-IDF", "S2": "Embedding kalimat", "S3": "Undersampling", "S4": "Oversampling",
             "S5": "Bagging & boosting", "S6": "Voting & stacking"}
FEATURES = {"tfidf": "TF-IDF", "lsa": "TF-IDF + LSA 300", "e5": "E5", "indobert": "IndoBERT"}
LABELS = ["Asli", "Hoaks"]
MAX_BATCH = 200

st.set_page_config(page_title="Deteksi Hoaks & Topik Berita", layout="wide")
st.markdown("""<style>
.card {border-radius: 14px; padding: 16px 20px; color: #fff; margin-bottom: 10px;}
.card .tag {font-size: .85rem; opacity: .85;}
.card .big {font-size: 2.2rem; font-weight: 800; line-height: 1.15;}
.card .sub {font-size: .92rem; opacity: .92; margin-top: 2px;}
</style>""", unsafe_allow_html=True)


# ---------- saved files ----------
@st.cache_data
def load_tables():
    names = {"reg": "registry.csv", "cv": "results_cv.csv", "test": "test_set.csv", "pred": "test_predictions.csv"}
    tables = {key: pd.read_csv(ART / file) for key, file in names.items()}
    tables["meta"] = json.loads((ART / "meta.json").read_text(encoding="utf-8"))
    return tables


@st.cache_resource
def feature_store():
    """Features of the text analysed last, so several models share one embedding."""
    return {"text": None, "cache": {}}


if not (ART / "registry.csv").exists():
    st.error("The model files are missing. Run section 6 (Export for the app) at the end of fp_v4.ipynb first.")
    st.stop()
T = load_tables()
REG, META = T["reg"], T["meta"]
TOPICS = META["topics"]


def topic_name(name):
    return name.replace("_", " & ").capitalize()


def describe(row):
    """Short name of a model for tables and titles."""
    if row["scenario"] in ("S5", "S6"):
        return row["method"]
    return f"{row['model'].split(' | ')[0]} · {row['method']}"


def level(value, high, mid):
    return "tinggi" if value >= high else "sedang" if value >= mid else "rendah"


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=20, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


# ---------- prediction (cached, so changing a setting does not recompute) ----------
@st.cache_data(show_spinner=False, max_entries=512)
def predict_one(text, file):
    start = time.perf_counter()
    cleaned = P.clean_text(text)
    store = feature_store()
    if store["text"] != text:
        store["text"], store["cache"] = text, {}
    out = P.predict_texts(file, [cleaned], store["cache"])
    bundle = P.load_bundle(file)
    if bundle["task"] == "topic":
        proba = out["proba"][0]
        label = int(out["label"][0])
        result = {"label": label, "proba": proba.tolist(), "explain": P.explain(file, cleaned, label)}
    else:
        result = {"label": int(out["label"][0]), "p": float(out["p"][0]), "score": float(out["score"][0]),
                  "p_cut": float(out["p_cut"]), "calibrated": bundle["calib"] is not None,
                  "explain": P.explain(file, cleaned, 1)}
    result["seconds"] = time.perf_counter() - start
    return result


# ---------- charts ----------
def gauge(p, cut):
    figure = go.Figure()
    figure.add_shape(type="rect", x0=0, x1=1, y0=0, y1=1, fillcolor="rgba(128,128,128,.25)", line_width=0)
    figure.add_shape(type="rect", x0=0, x1=p, y0=0, y1=1, fillcolor=RED if p > cut else BLUE, line_width=0)
    figure.add_shape(type="line", x0=cut, x1=cut, y0=-0.3, y1=1.3, line=dict(color="#222", width=2, dash="dot"))
    figure.add_annotation(x=cut, y=1.55, text=f"batas {cut:.0%}", showarrow=False, font=dict(size=12))
    figure.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=False, zeroline=False)
    figure.update_yaxes(visible=False, range=[-0.5, 1.9])
    return style(figure, 120)


def topic_bars(proba, predicted):
    order = np.argsort(proba)
    figure = go.Figure(go.Bar(
        x=np.array(proba)[order], y=[topic_name(TOPICS[i]) for i in order], orientation="h",
        marker_color=[BLUE if i == predicted else GREY for i in order],
        text=[f"{proba[i]:.1%}" for i in order], textposition="outside", cliponaxis=False))
    figure.update_xaxes(range=[0, 1.12], tickformat=".0%", showgrid=False)
    return style(figure, 330)


def effect_chart(table, positive, negative, color_positive, color_negative):
    table = table.sort_values("effect")
    figure = go.Figure(go.Bar(x=table["effect"], y=table["word"], orientation="h",
                              marker_color=[color_positive if v > 0 else color_negative for v in table["effect"]]))
    figure.update_xaxes(title=f"← {negative}      {positive} →", zeroline=True)
    return style(figure, 40 + 26 * len(table))


# ---------- result blocks ----------
def card(tag, big, sub, color):
    st.markdown(f'<div class="card" style="background:{color}"><div class="tag">{tag}</div>'
                f'<div class="big">{big}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def show_explanation(result, positive, negative, color_positive, color_negative):
    if result["explain"] is not None:
        with st.expander("Kata yang paling memengaruhi hasil (model linear TF-IDF)"):
            st.plotly_chart(effect_chart(result["explain"], positive, negative, color_positive, color_negative))
            st.caption("Pengaruh = bobot kata × nilai TF-IDF kata itu di teks ini.")


def show_hoax(result, truth):
    hoax, p, cut = result["label"] == 1, result["p"], result["p_cut"]
    certainty = min(1.0, max(0.0, (p - cut) / (1 - cut) if hoax else (cut - p) / cut))
    card(TASKS["label"], "HOAKS" if hoax else "ASLI",
         f"peluang hoaks {p:.1%} · batas keputusan model {cut:.1%}", RED if hoax else BLUE)
    st.markdown(f"Peluang hoaks **{p:.1%}** · batas keputusan **{cut:.1%}** · keyakinan **{certainty:.0%}** ({level(certainty, .6, .3)})",
                help="Teks dinyatakan hoaks bila peluangnya di atas batas keputusan. Keyakinan = jarak peluang dari batas: 0% tepat di batas, 100% di ujung skala.")
    st.plotly_chart(gauge(p, cut))
    if result["calibrated"]:
        st.caption(f"Perkiraan dari margin SVM ({result['score']:+.2f}), bukan peluang asli model.")
    if truth is not None:
        right = (truth["label"] == 1) == hoax
        st.markdown(f"Label asli data uji: **{LABELS[truth['label']]}** (sumber {truth['source']}) — "
                    + ("prediksi benar" if right else "prediksi salah"))
    show_explanation(result, "hoaks", "asli", RED, BLUE)


def show_topic(result, truth):
    proba, predicted = result["proba"], result["label"]
    top = np.argsort(proba)[::-1][:3]
    certainty = proba[predicted]
    card(TASKS["topic"], topic_name(TOPICS[predicted]), f"keyakinan {certainty:.1%} ({level(certainty, .8, .5)})", DARK)
    st.markdown("Tiga teratas: " + " · ".join(f"**{topic_name(TOPICS[i])}** {proba[i]:.1%}" for i in top))
    st.plotly_chart(topic_bars(proba, predicted))
    if truth is not None:
        right = TOPICS[predicted] == truth["topic"]
        st.markdown(f"Label topik data uji: **{topic_name(truth['topic'])}** (label dari Jev, bukan dari manusia) — "
                    + ("prediksi sama" if right else "prediksi berbeda"))
    show_explanation(result, f"ke {topic_name(TOPICS[predicted])}", "menjauhi", BLUE, GREY)


def show_comparison(task, rows, text, truth):
    results = [predict_one(text, row["file"]) for row in rows]
    if task == "label":
        table = pd.DataFrame({
            "Skenario": [f"{r['scenario']} · {SCENARIOS[r['scenario']]}" for r in rows],
            "Model": [describe(r) for r in rows],
            "Hasil": [LABELS[x["label"]] for x in results],
            "Peluang hoaks (%)": [100 * x["p"] for x in results],
            "Batas (%)": [100 * x["p_cut"] for x in results],
            "F1 uji": [r["test_f1"] for r in rows]})
        votes = sum(x["label"] for x in results)
        a, b = st.columns(2)
        a.metric("Suara model", f"{votes} dari {len(rows)} memilih hoaks")
        b.metric("Mayoritas", "HOAKS" if votes * 2 > len(rows) else "ASLI" if votes * 2 < len(rows) else "Seri")
        st.dataframe(table, hide_index=True, column_config={
            "Peluang hoaks (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "Batas (%)": st.column_config.NumberColumn(format="%.1f"), "F1 uji": st.column_config.NumberColumn(format="%.3f")})
    else:
        probas = np.array([x["proba"] for x in results])
        table = pd.DataFrame({
            "Skenario": [f"{r['scenario']} · {SCENARIOS[r['scenario']]}" for r in rows],
            "Model": [describe(r) for r in rows],
            "Topik": [topic_name(TOPICS[x["label"]]) for x in results],
            "Keyakinan (%)": [100 * max(x["proba"]) for x in results],
            "F1 uji": [r["test_f1"] for r in rows]})
        counts = pd.Series(table["Topik"]).value_counts()
        st.metric("Topik paling banyak dipilih", f"{counts.index[0]} ({counts.iloc[0]} dari {len(rows)} model)")
        st.dataframe(table, hide_index=True, column_config={
            "Keyakinan (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "F1 uji": st.column_config.NumberColumn(format="%.3f")})
        figure = go.Figure(go.Heatmap(z=probas, x=[topic_name(t) for t in TOPICS], y=[r["scenario"] for r in rows],
                                      colorscale="Blues", zmin=0, zmax=1, text=np.round(probas, 2), texttemplate="%{text}"))
        figure.update_yaxes(autorange="reversed")
        st.plotly_chart(style(figure, 60 + 45 * len(rows)))
    if truth is not None:
        st.caption("Label data uji: " + (f"**{LABELS[truth['label']]}**" if task == "label" else f"**{topic_name(truth['topic'])}**"))


# ---------- sidebar ----------
COMPARE = "Bandingkan semua skenario"
with st.sidebar:
    st.title("Pengaturan")
    active = [task for task, name in TASKS.items() if st.checkbox(name, True, key=f"use_{task}")]
    mode = st.radio("Model yang dipakai", ["Terbaik (menurut CV)", "Pilih skenario", COMPARE],
                    help="Terbaik = model dengan F1 makro cross-validation tertinggi untuk tiap tugas.")
    chosen = {}
    for task in active:
        part = REG[REG["task"] == task].sort_values("scenario")
        if mode == COMPARE:
            chosen[task] = part.to_dict("records")
        elif mode == "Pilih skenario":
            options = part["scenario"].tolist()
            pick = st.selectbox(f"{TASKS[task]}", options, index=options.index(part.loc[part["is_best"], "scenario"].iloc[0]),
                                format_func=lambda s, part=part: f"{s} · {SCENARIOS[s]} (F1 uji {part.loc[part['scenario'] == s, 'test_f1'].iloc[0]:.3f})")
            chosen[task] = part[part["scenario"] == pick].to_dict("records")
        else:
            chosen[task] = part[part["is_best"]].to_dict("records")

st.title("Deteksi Hoaks & Klasifikasi Topik Berita Indonesia")
st.caption("FP Data Mining Kelompok 3")
tab_predict, tab_results, tab_data = st.tabs(["🔎 Prediksi", "📊 Hasil", "🗂️ Data"])


# ---------- tab: predict ----------
ALL_TOPICS = "Seluruh Topik"


@st.cache_data
def example_pool():
    return P.good_examples(T["test"])


def load_example(label):
    """A random good example of this label, from the topic chosen in the dropdown (or from every topic)."""
    pool = example_pool()
    pool = pool[pool["label"] == label]
    topic = st.session_state.get("example_topic", ALL_TOPICS)
    if topic != ALL_TOPICS:
        pool = pool[pool["topic_name"] == topic]
    if pool.empty:
        return
    row = pool.sample(1).iloc[0]
    st.session_state["text"] = row["text"]
    st.session_state["analyzed"] = row["text"]
    st.session_state["truth"] = {"text": row["text"], "label": int(row["label"]), "topic": row["topic_name"], "source": row["source"]}


def analyze():
    """The text in the box is what gets analysed; the true labels only stay if it is still the loaded example."""
    truth = st.session_state.get("truth")
    if not truth or truth["text"] != st.session_state["text"]:
        st.session_state["truth"] = None
    st.session_state["analyzed"] = st.session_state["text"]


def render_results(text, truth=None):
    """Everything shown for one text: the cleaned text, then one result per chosen task (or a comparison of all scenarios)."""
    cleaned = P.clean_text(text)
    words = len(text.split())
    with st.expander(f"Teks yang dilihat model ({len(cleaned.split())} kata setelah dibersihkan)"):
        st.write(cleaned or "(kosong)")
    if not cleaned:
        st.error("Tidak ada kata yang tersisa setelah pembersihan (angka, tanda baca dan tautan dibuang).")
        return
    if words < 10:
        st.warning(f"Teks hanya {words} kata. Data latih hanya berisi teks minimal 10 kata, jadi hasilnya kurang bisa diandalkan.")
    if len(cleaned.split()) > 350 and any(r["features"] in ("e5", "indobert") for rows in chosen.values() for r in rows):
        st.caption("Model embedding hanya membaca sekitar 512 token pertama.")
    with st.spinner("Memuat model dan menghitung (pertama kali bisa beberapa detik)..."):
        if mode == COMPARE:
            for task in active:
                st.subheader(TASKS[task])
                show_comparison(task, chosen[task], text, truth)
        else:
            for column, task in zip(st.columns(len(active)), active):
                with column:
                    (show_hoax if task == "label" else show_topic)(predict_one(text, chosen[task][0]["file"]), truth)


def batch_models():
    """One model per task for a CSV (the comparison mode uses the best model, since a table cannot hold six)."""
    return {task: chosen[task][0] if mode != COMPARE else REG[(REG["task"] == task) & REG["is_best"]].iloc[0].to_dict() for task in active}


def batch_signature():
    return tuple((task, row["file"]) for task, row in batch_models().items())


def make_batch_table(raw):
    """The same numbers as the single-text result, one row per text."""
    cleaned = [P.clean_text(t) for t in raw]
    cache, table = {}, pd.DataFrame({"Teks": [t[:140] + ("…" if len(t) > 140 else "") for t in raw]})
    for task, row in batch_models().items():
        out = P.predict_texts(row["file"], cleaned, cache)
        if task == "label":
            p, cut = out["p"], out["p_cut"]
            hoax = out["label"] == 1
            table["Deteksi hoaks"] = np.array(LABELS)[out["label"]]
            table["Peluang hoaks (%)"] = 100 * p
            table["Keyakinan hoaks (%)"] = 100 * np.clip(np.where(hoax, (p - cut) / (1 - cut), (cut - p) / cut), 0, 1)
        else:
            table["Topik"] = [topic_name(TOPICS[i]) for i in out["label"]]
            table["Keyakinan topik (%)"] = 100 * out["proba"].max(axis=1)
    return table


def read_csv(upload):
    try:
        return pd.read_csv(upload)
    except UnicodeDecodeError:
        upload.seek(0)
        return pd.read_csv(upload, encoding="latin-1")


def show_batch():
    state = st.session_state.get("batch")
    if not state:
        return
    if state["signature"] != batch_signature():
        st.caption("Pengaturan model berubah. Klik **Analisis** untuk memperbarui tabel.")
        return
    table = state["table"]
    a, b = st.columns(2)
    if "Deteksi hoaks" in table:
        a.metric("Diprediksi hoaks", f"{(table['Deteksi hoaks'] == 'Hoaks').sum()} dari {len(table)} teks")
    if "Topik" in table:
        b.metric("Topik terbanyak", table["Topik"].value_counts().index[0])
    columns = {name: st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f") for name in table.columns if name.endswith("(%)")}
    shown = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row",
                         column_config={"Teks": st.column_config.TextColumn(width="medium"), **columns})
    st.download_button("Unduh hasil (CSV)", table.assign(Teks=state["texts"]).to_csv(index=False), "hasil_prediksi.csv", "text/csv")
    if shown.selection.rows:
        st.divider()
        render_results(state["texts"][shown.selection.rows[0]])
    else:
        st.caption("Klik satu baris untuk melihat hasilnya selengkap prediksi satu teks.")


with tab_predict:
    input_mode = st.radio("Input", ["Satu teks", "Banyak teks (CSV)"], horizontal=True, label_visibility="collapsed")
    if input_mode == "Satu teks":
        st.session_state.setdefault("text", "")
        c1, c2, c3 = st.columns([1, 1, 1.3])
        c1.button("Contoh Berita Asli", on_click=load_example, args=(0,), width="stretch")
        c2.button("Contoh Hoaks", on_click=load_example, args=(1,), width="stretch")
        c3.selectbox("Topik contoh", [ALL_TOPICS] + TOPICS, key="example_topic", label_visibility="collapsed",
                     format_func=lambda t: t if t == ALL_TOPICS else topic_name(t))
        st.text_area("Teks berita atau klaim (bahasa Indonesia)", key="text", height=220,
                     placeholder="Tempel teks di sini, atau pakai tombol contoh dari data uji...")
        st.button("Analisis", type="primary", disabled=not active, on_click=analyze)

        text = st.session_state.get("analyzed", "")
        if not active:
            st.warning("Pilih minimal satu tugas di panel kiri.")
        elif text.strip():
            if text != st.session_state["text"]:
                st.caption("Teks di kotak sudah berubah. Klik **Analisis** untuk memperbarui hasil.")
            truth = st.session_state.get("truth")
            render_results(text, truth if truth and truth["text"] == text else None)
        else:
            st.caption("Tempel teks lalu klik **Analisis**, atau muat contoh dari data uji (label aslinya akan ditampilkan untuk perbandingan).")
    else:
        upload = st.file_uploader("File CSV dengan satu kolom berisi teks", type="csv")
        frame = read_csv(upload) if upload is not None else None
        if frame is not None:
            guess = next((i for i, c in enumerate(frame.columns) if "text" in c.lower() or "teks" in c.lower()), 0)
            column_name = st.selectbox("Kolom berisi teks", frame.columns, index=guess)
            if len(frame) > MAX_BATCH:
                st.warning(f"File berisi {len(frame):,} baris. Hanya {MAX_BATCH} baris pertama yang diproses.")
        if mode == COMPARE:
            st.caption("Untuk CSV, mode bandingkan memakai model terbaik tiap tugas.")
        if st.button("Analisis", type="primary", disabled=not active or frame is None):
            raw = frame[column_name].fillna("").astype(str).head(MAX_BATCH).tolist()
            with st.spinner(f"Memproses {len(raw)} teks..."):
                st.session_state["batch"] = {"table": make_batch_table(raw), "texts": raw, "signature": batch_signature()}
            if not all(P.clean_text(t) for t in raw):
                st.warning("Ada baris yang kosong setelah dibersihkan; hasilnya tidak berarti.")
        show_batch()


# ---------- tab: results ----------
def scenario_dots(task):
    part = REG[REG["task"] == task].sort_values("scenario")
    x = [f"{s}<br>{SCENARIOS[s]}" for s in part["scenario"]]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=x, y=part["cv_f1"], mode="markers", name="Cross-validation (rata-rata ± std)", marker=dict(size=12, color=BLUE),
                                error_y=dict(type="data", array=part["cv_f1_std"], visible=True)))
    figure.add_trace(go.Scatter(x=x, y=part["test_f1"], mode="markers", name="Data uji", marker=dict(size=12, color=RED, symbol="diamond")))
    figure.update_yaxes(title="F1 makro (sumbu tidak mulai dari 0)", gridcolor="rgba(128,128,128,.2)")
    figure.update_layout(showlegend=True, legend=dict(orientation="h", y=1.15))
    return style(figure, 380).update_layout(showlegend=True)


def model_table(task):
    part = REG[REG["task"] == task].sort_values("scenario")
    return pd.DataFrame({
        "Skenario": [f"{r.scenario} · {SCENARIOS[r.scenario]}" + (" (terbaik)" if r.is_best else "") for r in part.itertuples()],
        "Model": [describe(r._asdict()) for r in part.itertuples()],
        "Fitur": [FEATURES[f] for f in part["features"]],
        "F1 CV": part["cv_f1"], "Std CV": part["cv_f1_std"], "Akurasi uji": part["test_accuracy"],
        "Presisi uji": part["test_precision"], "Recall uji": part["test_recall"], "F1 uji": part["test_f1"],
        "Waktu CV (dtk)": part["cv_seconds"]})


def confusion_figure(task, row, normalise):
    column = f"{task}|{row['scenario']}|{row['method']}|{row['model']}"
    names = LABELS if task == "label" else [topic_name(t) for t in TOPICS]
    truth = T["test"]["label"] if task == "label" else T["test"]["topic_name"].map(TOPICS.index)
    predicted = T["pred"][column]
    matrix = confusion_matrix(truth, predicted, labels=range(len(names)))
    shown = matrix / matrix.sum(axis=1, keepdims=True) if normalise else matrix
    figure = go.Figure(go.Heatmap(z=shown, x=names, y=names, colorscale="Blues", showscale=False,
                                  text=[[f"{v:.0%}" if normalise else f"{v:,}" for v in line] for line in shown], texttemplate="%{text}"))
    figure.update_xaxes(title="Prediksi", side="bottom")
    figure.update_yaxes(title="Sebenarnya", autorange="reversed")
    report = pd.DataFrame(classification_report(truth, predicted, labels=range(len(names)), target_names=names,
                                                output_dict=True, zero_division=0)).T
    return figure, report


with tab_results:
    st.subheader("Model terbaik per tugas")
    for column, task in zip(st.columns(2), TASKS):
        best = REG[(REG["task"] == task) & REG["is_best"]].iloc[0].to_dict()
        with column, st.container(border=True):
            st.markdown(f"**{TASKS[task]}** · {best['scenario']} {SCENARIOS[best['scenario']]} — {describe(best)}")
            a, b, c, d = st.columns(4)
            a.metric("F1 makro uji", f"{best['test_f1']:.3f}")
            b.metric("Akurasi uji", f"{best['test_accuracy']:.3f}")
            c.metric("Presisi uji", f"{best['test_precision']:.3f}")
            d.metric("Recall uji", f"{best['test_recall']:.3f}")

    st.subheader("Perbandingan 6 skenario")
    for column, task in zip(st.columns(2), TASKS):
        with column:
            st.markdown(f"**{TASKS[task]}**")
            st.plotly_chart(scenario_dots(task))
    for task in TASKS:
        st.markdown(f"**{TASKS[task]}**")
        st.dataframe(model_table(task), hide_index=True, column_config={
            name: st.column_config.NumberColumn(format="%.3f") for name in ["F1 CV", "Std CV", "Akurasi uji", "Presisi uji", "Recall uji", "F1 uji"]}
            | {"Waktu CV (dtk)": st.column_config.NumberColumn(format="%.0f")})

    st.subheader("Confusion Matrix")
    ca, cb, cc = st.columns([1, 2, 1])
    task_pick = ca.radio("Tugas", list(TASKS), format_func=TASKS.get, horizontal=True)
    part = REG[REG["task"] == task_pick].sort_values("scenario")
    scenario_pick = cb.selectbox("Skenario", part["scenario"], index=int(np.argmax(part["is_best"].to_numpy())),
                                 format_func=lambda s: f"{s} · {SCENARIOS[s]} — {describe(part[part['scenario'] == s].iloc[0].to_dict())}")
    normalise = cc.toggle("Persen per baris", True)
    figure, report = confusion_figure(task_pick, part[part["scenario"] == scenario_pick].iloc[0].to_dict(), normalise)
    left, right = st.columns([1.1, 1])
    left.plotly_chart(style(figure, 460))
    report = report.rename(columns={"precision": "Presisi", "recall": "Recall", "f1-score": "F1", "support": "Jumlah"})
    right.dataframe(report.style.format({"Presisi": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "Jumlah": "{:.0f}"}), height="content")

    with st.expander("Semua eksperimen cross-validation"):
        cv = T["cv"]
        f1, f2, f3 = st.columns(3)
        task_filter = f1.multiselect("Tugas", list(TASKS), list(TASKS), format_func=TASKS.get)
        scenario_filter = f2.multiselect("Skenario", list(SCENARIOS), list(SCENARIOS))
        tuning = f3.checkbox("Tampilkan baris tuning hyperparameter", False)
        view = cv[cv["task"].isin(task_filter) & cv["scenario"].isin(scenario_filter)]
        if not tuning:
            view = view[~view["method"].str.endswith("tuning")]
        view = view.sort_values("f1_mean", ascending=False)[["task", "scenario", "method", "model", "accuracy", "precision", "recall", "f1_mean", "f1_std", "seconds"]]
        st.dataframe(view, hide_index=True, column_config={
            name: st.column_config.NumberColumn(format="%.3f") for name in ["accuracy", "precision", "recall", "f1_mean", "f1_std"]})


# ---------- tab: data ----------
FIGURES = {"missing_text": "Teks kosong per sumber", "duplicate_texts": "Teks duplikat per sumber",
           "url": "Teks yang memuat tautan", "quote_marks": "Teks yang memuat tanda kutip", "exclamation": "Teks yang memuat tanda seru",
           "texts_per_topic": "Jumlah teks per topik", "hoax_share_per_topic": "Asli dan hoaks per topik"}

with tab_data:
    st.subheader("Data yang dipakai")
    a, b, c, d, e = st.columns(5)
    a.metric("Teks setelah dibersihkan", f"{META['texts']:,}")
    b.metric("Data latih", f"{META['train']:,}")
    c.metric("Data uji", f"{META['test']:,}")
    d.metric("Berita asli", f"{META['real']:,} ({META['real'] / META['texts']:.0%})")
    e.metric("Hoaks", f"{META['hoax']:,} ({META['hoax'] / META['texts']:.0%})")
    st.caption(f"Berita asli dari CNN, Kompas dan Tempo; hoaks dari TurnBackHoax. Topik dilabeli oleh Jev (LLM) dengan keyakinan median "
               f"{META['jev_median_confidence']:.2f}, biaya ${META['jev_cost']:.2f}. Topik dengan kurang dari 100 teks digabung ke *lainnya*.")
    st.subheader("Grafik EDA")
    names = [n for n in FIGURES if (ART / "figures" / f"{n}.png").exists()]
    for left, right in zip(names[::2], names[1::2] + [None]):
        for column, name in zip(st.columns(2), [left, right]):
            if name:
                column.image(str(ART / "figures" / f"{name}.png"), caption=FIGURES[name], width="stretch")
    st.caption("Tanda kutip, tautan dan tanda seru sangat berbeda antara berita dan hoaks: model bisa saja mengenali sumbernya. Karena itu teks dibersihkan sebelum masuk model.")
