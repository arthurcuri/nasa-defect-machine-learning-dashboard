import streamlit as st
import polars as pl
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from streamlit_echarts import st_echarts

# --- CONSTANTS ---
DATASETS = ["CM1", "JM1", "KC1", "PC1"]

COMMON_METRICS = [
    "LOC_BLANK", "BRANCH_COUNT", "LOC_CODE_AND_COMMENT", "LOC_COMMENTS",
    "CYCLOMATIC_COMPLEXITY", "DESIGN_COMPLEXITY", "ESSENTIAL_COMPLEXITY",
    "LOC_EXECUTABLE", "HALSTEAD_CONTENT", "HALSTEAD_DIFFICULTY",
    "HALSTEAD_EFFORT", "HALSTEAD_ERROR_EST", "HALSTEAD_LENGTH",
    "HALSTEAD_LEVEL", "HALSTEAD_PROG_TIME", "HALSTEAD_VOLUME",
    "NUM_OPERANDS", "NUM_OPERATORS", "NUM_UNIQUE_OPERANDS",
    "NUM_UNIQUE_OPERATORS", "LOC_TOTAL",
]

METRIC_LABELS = {
    "LOC_BLANK": "Linhas em Branco",
    "BRANCH_COUNT": "Branches",
    "LOC_CODE_AND_COMMENT": "Codigo + Comentario",
    "LOC_COMMENTS": "Comentarios",
    "CYCLOMATIC_COMPLEXITY": "Compl. Ciclomatica",
    "DESIGN_COMPLEXITY": "Compl. Design",
    "ESSENTIAL_COMPLEXITY": "Compl. Essencial",
    "LOC_EXECUTABLE": "Linhas Executaveis",
    "HALSTEAD_CONTENT": "Halstead Content",
    "HALSTEAD_DIFFICULTY": "Halstead Difficulty",
    "HALSTEAD_EFFORT": "Halstead Effort",
    "HALSTEAD_ERROR_EST": "Halstead Error Est.",
    "HALSTEAD_LENGTH": "Halstead Length",
    "HALSTEAD_LEVEL": "Halstead Level",
    "HALSTEAD_PROG_TIME": "Halstead Prog Time",
    "HALSTEAD_VOLUME": "Halstead Volume",
    "NUM_OPERANDS": "Num. Operandos",
    "NUM_OPERATORS": "Num. Operadores",
    "NUM_UNIQUE_OPERANDS": "Operandos Unicos",
    "NUM_UNIQUE_OPERATORS": "Operadores Unicos",
    "LOC_TOTAL": "Total LOC",
}


@st.cache_data
def get_dataset():
    frames = []
    for name in DATASETS:
        df = pl.read_csv(f"data/{name}.csv")
        label_col = "label" if "label" in df.columns else "Defective"
        cols = [c for c in COMMON_METRICS if c in df.columns] + [label_col]
        df = df.select(cols)
        df = df.with_columns(
            (pl.col(label_col).str.strip_chars().str.to_uppercase() == "Y")
            .cast(pl.Int8).alias("defective")
        ).drop(label_col)
        df = df.with_columns(pl.lit(name).alias("dataset"))
        frames.append(df)
    return pl.concat(frames)


df = get_dataset()

st.title(":material/model_training: Modelos de Machine Learning")
st.markdown(
    "Comparacao de classificadores na predicao de defeitos de software, "
    "avaliados com validacao cruzada estratificada. Inclui analise de importancia "
    "de features e impacto do desbalanceamento de classes."
)

# --- Sidebar ---
with st.sidebar:
    st.title(":material/tune: Configuracao")
    train_ds = st.selectbox("Dataset", options=DATASETS, key="ml_ds")
    n_folds = st.slider("Folds (CV)", min_value=3, max_value=10, value=5, key="ml_folds")
    use_balanced = st.toggle("Class weight balanceado", value=False, key="ml_balanced")

# --- Run button ---
run = st.button("Executar Treinamento", type="primary")


@st.cache_data
def train_models(dataset_name, folds, balanced):
    subset = df.filter(pl.col("dataset") == dataset_name)
    X = subset.select(COMMON_METRICS).to_numpy()
    y = subset["defective"].to_numpy()
    X = np.nan_to_num(X, nan=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cw = "balanced" if balanced else None

    models = {
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight=cw), X),
        "Gradient Boosting": (GradientBoostingClassifier(n_estimators=100, random_state=42), X),
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42, class_weight=cw), X_scaled),
        "KNN (k=5)": (KNeighborsClassifier(n_neighbors=5), X_scaled),
        "SVM (RBF)": (SVC(kernel="rbf", random_state=42, probability=True, class_weight=cw), X_scaled),
    }

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    results = []

    for name, (model, data) in models.items():
        acc = cross_val_score(model, data, y, cv=cv, scoring="accuracy")
        prec = cross_val_score(model, data, y, cv=cv, scoring="precision")
        rec = cross_val_score(model, data, y, cv=cv, scoring="recall")
        f1 = cross_val_score(model, data, y, cv=cv, scoring="f1")
        auc = cross_val_score(model, data, y, cv=cv, scoring="roc_auc")
        results.append({
            "model": name,
            "accuracy": round(float(acc.mean()), 4),
            "precision": round(float(prec.mean()), 4),
            "recall": round(float(rec.mean()), 4),
            "f1": round(float(f1.mean()), 4),
            "auc_roc": round(float(auc.mean()), 4),
            "acc_std": round(float(acc.std()), 4),
        })

    # Feature importance
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight=cw)
    rf.fit(X, y)
    importances = rf.feature_importances_.tolist()

    return results, importances


if run:
    with st.spinner("Treinando modelos..."):
        results, importances = train_models(train_ds, n_folds, use_balanced)
        st.session_state["ml_results"] = results
        st.session_state["ml_importances"] = importances
        st.session_state["ml_done"] = True
        st.session_state["ml_config"] = f"{train_ds} | {n_folds}-fold | {'Balanceado' if use_balanced else 'Sem peso'}"

if not st.session_state.get("ml_done"):
    st.info("Configure os parametros na barra lateral e clique em Executar.", icon=":material/info:")
    st.stop()

results = st.session_state["ml_results"]
importances = st.session_state["ml_importances"]
config_label = st.session_state.get("ml_config", "")

st.caption(f"Configuracao: **{config_label}**")

# --- KPIs ---
res_sorted = sorted(results, key=lambda x: x["f1"], reverse=True)
best = res_sorted[0]

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Melhor Modelo", best["model"], border=True)
with col2:
    st.metric("Melhor F1-Score", f"{best['f1']:.4f}", border=True)
with col3:
    st.metric("Melhor AUC-ROC", f"{best['auc_roc']:.4f}", border=True)
with col4:
    st.metric("Melhor Recall", f"{best['recall']:.4f}", border=True)

# ==========================================
# Results Table
# ==========================================
st.subheader(":material/table_chart: Resultados da Validacao Cruzada")
res_df = pl.DataFrame(res_sorted)
st.dataframe(
    res_df.select(
        pl.col("model").alias("Modelo"),
        pl.col("accuracy").alias("Accuracy"),
        pl.col("precision").alias("Precision"),
        pl.col("recall").alias("Recall"),
        pl.col("f1").alias("F1-Score"),
        pl.col("auc_roc").alias("AUC-ROC"),
    ).to_pandas(),
    use_container_width=True,
    hide_index=True,
)

# ==========================================
# ROW: Comparison charts
# ==========================================
st.subheader(":material/bar_chart: Comparacao de Modelos")
row_left, row_right = st.columns(2, gap="small")

with row_left:
    model_names = [r["model"] for r in res_sorted]
    metrics_map = {
        "Accuracy": [r["accuracy"] for r in res_sorted],
        "Precision": [r["precision"] for r in res_sorted],
        "Recall": [r["recall"] for r in res_sorted],
        "F1-Score": [r["f1"] for r in res_sorted],
        "AUC-ROC": [r["auc_roc"] for r in res_sorted],
    }
    colors = ["#5470c6", "#91cc75", "#fac858", "#ee6666", "#73c0de"]

    series_list = []
    for i, (mname, mvals) in enumerate(metrics_map.items()):
        series_list.append({
            "name": mname, "type": "bar", "data": mvals, "itemStyle": {"color": colors[i]},
        })

    bar_opts = {
        "title": {"text": "Metricas por Modelo", "left": "center", "top": 5},
        "toolbox": {"feature": {"saveAsImage": {}, "magicType": {"type": ["line", "bar"]}}},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"bottom": "0"},
        "grid": {"left": "3%", "right": "4%", "bottom": "14%", "containLabel": True},
        "xAxis": {"type": "category", "data": model_names, "axisLabel": {"rotate": 15}},
        "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Score"},
        "series": series_list,
    }
    st_echarts(options=bar_opts, height="450px", key="models_bar", theme="streamlit")

with row_right:
    # Radar
    radar_indicators = [{"name": m, "max": 1} for m in metrics_map.keys()]
    radar_data = []
    for r in res_sorted:
        radar_data.append({
            "name": r["model"],
            "value": [r["accuracy"], r["precision"], r["recall"], r["f1"], r["auc_roc"]],
        })

    radar_opts = {
        "title": {"text": "Perfil dos Modelos", "left": "center", "top": 5},
        "tooltip": {"trigger": "item"},
        "legend": {"bottom": "0", "type": "scroll"},
        "radar": {"indicator": radar_indicators, "center": ["50%", "55%"], "radius": "60%"},
        "series": [{"type": "radar", "data": radar_data, "areaStyle": {"opacity": 0.08}}],
    }
    st_echarts(options=radar_opts, height="450px", key="radar_models", theme="streamlit")

# ==========================================
# Feature Importance
# ==========================================
st.subheader(":material/sort: Importancia das Features")
st.caption("Calculada via Gini impurity no Random Forest.")

imp_pairs = sorted(zip(COMMON_METRICS, importances), key=lambda x: x[1], reverse=True)[:15]
imp_names = [METRIC_LABELS.get(m, m) for m, _ in imp_pairs]
imp_vals = [round(v, 4) for _, v in imp_pairs]

imp_opts = {
    "title": {"text": "Top 15 Features — Random Forest", "left": "center", "top": 5},
    "toolbox": {"feature": {"saveAsImage": {}}},
    "tooltip": {"trigger": "axis"},
    "grid": {"left": "28%", "right": "8%", "bottom": "5%", "top": "12%"},
    "xAxis": {"type": "value", "name": "Importancia (Gini)"},
    "yAxis": {"type": "category", "data": imp_names[::-1], "axisLabel": {"fontSize": 11}},
    "series": [{
        "type": "bar",
        "data": imp_vals[::-1],
        "itemStyle": {"color": "#5470c6"},
        "label": {"show": True, "position": "right", "formatter": "{c}"},
    }],
}
st_echarts(options=imp_opts, height="450px", key="importance", theme="streamlit")

# ==========================================
# Cross-dataset comparison
# ==========================================
st.subheader(":material/compare: Comparacao entre Datasets")
st.caption(
    "Desempenho do Random Forest em cada dataset, com e sem balanceamento. "
    "Demonstra o impacto do desbalanceamento de classes na predicao."
)


@st.cache_data
def cross_dataset_comparison():
    comparison = []
    for ds_name in DATASETS:
        subset = df.filter(pl.col("dataset") == ds_name)
        X = subset.select(COMMON_METRICS).to_numpy()
        y = subset["defective"].to_numpy()
        X = np.nan_to_num(X, nan=0.0)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        rf_plain = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_bal = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced")

        f1_plain = round(float(cross_val_score(rf_plain, X, y, cv=cv, scoring="f1").mean()), 4)
        rec_plain = round(float(cross_val_score(rf_plain, X, y, cv=cv, scoring="recall").mean()), 4)
        f1_bal = round(float(cross_val_score(rf_bal, X, y, cv=cv, scoring="f1").mean()), 4)
        rec_bal = round(float(cross_val_score(rf_bal, X, y, cv=cv, scoring="recall").mean()), 4)

        n_def = int(subset.filter(pl.col("defective") == 1).height)
        ratio = round((subset.height - n_def) / n_def, 1) if n_def > 0 else 0

        comparison.append({
            "dataset": ds_name,
            "ratio": ratio,
            "f1_plain": f1_plain,
            "f1_bal": f1_bal,
            "rec_plain": rec_plain,
            "rec_bal": rec_bal,
        })
    return comparison


if st.button("Executar Comparacao Cross-Dataset"):
    with st.spinner("Treinando em todos os datasets..."):
        comp = cross_dataset_comparison()
        st.session_state["cross_comp"] = comp
        st.session_state["cross_done"] = True

if st.session_state.get("cross_done"):
    comp = st.session_state["cross_comp"]
    comp_ds = [c["dataset"] for c in comp]

    row_c1, row_c2 = st.columns(2)

    with row_c1:
        f1_opts = {
            "title": {"text": "F1-Score: Sem Peso vs Balanceado", "left": "center", "top": 5},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"bottom": "0"},
            "grid": {"left": "8%", "right": "5%", "bottom": "14%", "containLabel": True},
            "xAxis": {"type": "category", "data": comp_ds},
            "yAxis": {"type": "value", "min": 0, "max": 1, "name": "F1-Score"},
            "series": [
                {"name": "Sem peso", "type": "bar", "data": [c["f1_plain"] for c in comp],
                 "itemStyle": {"color": "#5470c6"}, "label": {"show": True, "position": "top", "fontSize": 10}},
                {"name": "Balanceado", "type": "bar", "data": [c["f1_bal"] for c in comp],
                 "itemStyle": {"color": "#91cc75"}, "label": {"show": True, "position": "top", "fontSize": 10}},
            ],
        }
        st_echarts(options=f1_opts, height="380px", key="cross_f1", theme="streamlit")

    with row_c2:
        rec_opts = {
            "title": {"text": "Recall: Sem Peso vs Balanceado", "left": "center", "top": 5},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"bottom": "0"},
            "grid": {"left": "8%", "right": "5%", "bottom": "14%", "containLabel": True},
            "xAxis": {"type": "category", "data": comp_ds},
            "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Recall"},
            "series": [
                {"name": "Sem peso", "type": "bar", "data": [c["rec_plain"] for c in comp],
                 "itemStyle": {"color": "#5470c6"}, "label": {"show": True, "position": "top", "fontSize": 10}},
                {"name": "Balanceado", "type": "bar", "data": [c["rec_bal"] for c in comp],
                 "itemStyle": {"color": "#91cc75"}, "label": {"show": True, "position": "top", "fontSize": 10}},
            ],
        }
        st_echarts(options=rec_opts, height="380px", key="cross_rec", theme="streamlit")

    # Imbalance ratio context
    ratio_data = []
    for c in comp:
        color = "#ee6666" if c["ratio"] > 10 else "#fac858" if c["ratio"] > 5 else "#91cc75"
        ratio_data.append({"value": c["ratio"], "itemStyle": {"color": color}})

    ratio_opts = {
        "title": {"text": "Razao de Desbalanceamento por Dataset", "left": "center", "top": 5},
        "tooltip": {"trigger": "axis", "formatter": "{b}: {c}:1"},
        "grid": {"left": "8%", "right": "10%", "bottom": "5%", "top": "15%", "containLabel": True},
        "xAxis": {"type": "category", "data": comp_ds},
        "yAxis": {"type": "value", "name": "Razao (Limpo : Defeituoso)"},
        "series": [{"type": "bar", "data": ratio_data, "label": {"show": True, "position": "top", "formatter": "{c}:1"}, "barWidth": "40%"}],
    }
    st_echarts(options=ratio_opts, height="320px", key="cross_ratio", theme="streamlit")

    st.markdown(
        """
        **Conclusao:** O balanceamento de classes melhora consistentemente o Recall 
        (capacidade de detectar modulos defeituosos) em todos os datasets. O F1-Score 
        tambem tende a melhorar, especialmente nos datasets mais desbalanceados (PC1, CM1).
        Para predicao de defeitos, recomenda-se sempre avaliar F1 e Recall alem da Accuracy.
        """
    )
