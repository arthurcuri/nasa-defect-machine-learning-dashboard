import streamlit as st
import polars as pl
import numpy as np
from scipy import stats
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

METRIC_GROUPS = {
    "Tamanho (LOC)": ["LOC_BLANK", "LOC_CODE_AND_COMMENT", "LOC_COMMENTS", "LOC_EXECUTABLE", "LOC_TOTAL"],
    "Complexidade": ["CYCLOMATIC_COMPLEXITY", "DESIGN_COMPLEXITY", "ESSENTIAL_COMPLEXITY", "BRANCH_COUNT"],
    "Halstead": ["HALSTEAD_CONTENT", "HALSTEAD_DIFFICULTY", "HALSTEAD_EFFORT", "HALSTEAD_ERROR_EST",
                 "HALSTEAD_LENGTH", "HALSTEAD_LEVEL", "HALSTEAD_PROG_TIME", "HALSTEAD_VOLUME"],
    "Operadores": ["NUM_OPERANDS", "NUM_OPERATORS", "NUM_UNIQUE_OPERANDS", "NUM_UNIQUE_OPERATORS"],
}


# --- DATA LOADING ---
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

st.title(":material/bug_report: NASA Software Defect Prediction")
st.markdown(
    "Dashboard de analise exploratoria e predicao de defeitos em modulos de software "
    "utilizando os datasets NASA MDP.  \n"
    f"**Datasets:** {', '.join(DATASETS)} — "
    f"**Total de modulos:** {df.height:,} — "
    f"**Metricas:** {len(COMMON_METRICS)} metricas estaticas de codigo"
)

# --- SIDEBAR ---
with st.sidebar:
    st.title(":material/filter_alt: Filtros")
    selected_datasets = st.multiselect(
        "Datasets",
        options=DATASETS,
        default=DATASETS,
        key="datasets",
    )
    selected_group = st.selectbox(
        "Grupo de Metricas",
        options=["Todas"] + list(METRIC_GROUPS.keys()),
        key="metric_group",
    )
    selected_class = st.selectbox(
        "Classe",
        options=["Todos", "Defeituosos", "Nao-Defeituosos"],
        key="class_filter",
    )

# --- FILTER LOGIC ---
filtered = df.filter(pl.col("dataset").is_in(selected_datasets)) if selected_datasets else df
if selected_class == "Defeituosos":
    filtered = filtered.filter(pl.col("defective") == 1)
elif selected_class == "Nao-Defeituosos":
    filtered = filtered.filter(pl.col("defective") == 0)

active_metrics = COMMON_METRICS
if selected_group != "Todas":
    active_metrics = [m for m in METRIC_GROUPS[selected_group] if m in COMMON_METRICS]


# ==========================================
# ROW 1: KPIs
# ==========================================
total = filtered.height
n_def = filtered.filter(pl.col("defective") == 1).height
n_clean = total - n_def
defect_rate = (n_def / total * 100) if total > 0 else 0
avg_complexity = filtered["CYCLOMATIC_COMPLEXITY"].mean() if total > 0 else 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total de Modulos", f"{total:,}", border=True)
with col2:
    st.metric("Modulos Defeituosos", f"{n_def:,}", border=True)
with col3:
    st.metric("Taxa de Defeitos", f"{defect_rate:.1f}%", border=True)
with col4:
    st.metric("Compl. Ciclomatica Media", f"{avg_complexity:.1f}", border=True)

# ==========================================
# ROW 2: Distribution overview
# ==========================================
st.subheader(":material/stacked_bar_chart: Distribuicao por Dataset")
st.caption(
    "Volume de modulos e proporcao de defeituosos em cada dataset NASA. "
    "As taxas de defeitos variam significativamente entre projetos."
)
row2_1, row2_2 = st.columns([3, 2], gap="small")

with row2_1:
    summary = (
        df.filter(pl.col("dataset").is_in(selected_datasets))
        .group_by("dataset")
        .agg(pl.len().alias("total"), pl.col("defective").sum().alias("defeituosos"))
        .with_columns((pl.col("total") - pl.col("defeituosos")).alias("limpos"))
        .sort("dataset")
    )
    ds_names = summary["dataset"].to_list()
    clean_vals = summary["limpos"].to_list()
    defect_vals = summary["defeituosos"].to_list()

    stacked_opts = {
        "title": {"text": "Modulos por Dataset", "left": "center", "top": 5},
        "toolbox": {"feature": {"saveAsImage": {}, "restore": {}, "magicType": {"type": ["line", "bar"]}}},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"bottom": "0"},
        "grid": {"left": "3%", "right": "4%", "bottom": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": ds_names},
        "yAxis": {"type": "value", "name": "Modulos"},
        "series": [
            {"name": "Nao-Defeituosos", "type": "bar", "stack": "total", "data": clean_vals, "itemStyle": {"color": "#5470c6"}},
            {"name": "Defeituosos", "type": "bar", "stack": "total", "data": defect_vals, "itemStyle": {"color": "#ee6666"}},
        ],
    }
    st_echarts(options=stacked_opts, height="400px", key="stacked", theme="streamlit")

with row2_2:
    # Defect rate with conditional coloring
    rates = summary.with_columns((pl.col("defeituosos") / pl.col("total") * 100).round(1).alias("taxa"))
    rate_data = []
    for row in rates.to_dicts():
        color = "#ee6666" if row["taxa"] > 15 else "#fac858" if row["taxa"] > 10 else "#91cc75"
        rate_data.append({"value": row["taxa"], "itemStyle": {"color": color}})

    rate_opts = {
        "title": {"text": "Taxa de Defeitos (%)", "left": "center", "top": 5},
        "toolbox": {"feature": {"saveAsImage": {}}},
        "tooltip": {"trigger": "axis", "formatter": "{b}: {c}%"},
        "grid": {"left": "3%", "right": "12%", "bottom": "5%", "top": "15%", "containLabel": True},
        "xAxis": {"type": "value", "max": 25, "axisLabel": {"formatter": "{value}%"}},
        "yAxis": {"type": "category", "data": ds_names},
        "series": [{"type": "bar", "data": rate_data, "label": {"show": True, "position": "right", "formatter": "{c}%"}}],
    }
    st_echarts(options=rate_opts, height="400px", key="rate_bar", theme="streamlit")


# ==========================================
# ROW 3: Metrics Analysis
# ==========================================
st.subheader(":material/analytics: Analise de Metricas")
st.caption(
    "Comparacao das metricas entre modulos defeituosos e nao-defeituosos. "
    "Selecione uma metrica para explorar sua distribuicao."
)
row3_1, row3_2, row3_3 = st.columns(3)

with row3_1:
    # Radar: Median metrics by class (normalized) — always uses full data (ignoring class filter)
    all_filtered_ds = df.filter(pl.col("dataset").is_in(selected_datasets)) if selected_datasets else df
    defective_df = all_filtered_ds.filter(pl.col("defective") == 1)
    clean_df = all_filtered_ds.filter(pl.col("defective") == 0)

    radar_metrics = active_metrics[:8] if len(active_metrics) > 8 else active_metrics
    radar_labels = [METRIC_LABELS.get(m, m)[:16] for m in radar_metrics]

    # Normalize to 0-100 using p95 as max reference (avoids outlier distortion)
    def get_normalized_medians(subset, metrics, ref_df):
        vals = []
        for m in metrics:
            col_data = subset[m].drop_nulls()
            all_data = ref_df[m].drop_nulls()
            med = float(col_data.median()) if not col_data.is_empty() else 0
            p95 = float(all_data.quantile(0.95)) if not all_data.is_empty() else 1
            normalized = round(med / p95 * 100, 1) if p95 != 0 else 0
            vals.append(min(normalized, 100))  # cap at 100
        return vals

    def_vals = get_normalized_medians(defective_df, radar_metrics, all_filtered_ds)
    clean_vals_radar = get_normalized_medians(clean_df, radar_metrics, all_filtered_ds)

    # Set indicator max based on actual values so the polygon fills the chart
    radar_max_vals = [max(d, c, 1) for d, c in zip(def_vals, clean_vals_radar)]
    radar_indicators = [{"name": l, "max": round(v * 1.3)} for l, v in zip(radar_labels, radar_max_vals)]

    radar_opts = {
        "title": {"text": "Perfil de Metricas por Classe", "left": "center", "top": 0},
        "tooltip": {"trigger": "item"},
        "legend": {"bottom": "0", "data": ["Defeituoso", "Nao-Defeituoso"]},
        "radar": {
            "indicator": radar_indicators,
            "center": ["50%", "55%"],
            "radius": "55%",
        },
        "series": [
            {
                "type": "radar",
                "data": [
                    {
                        "name": "Defeituoso",
                        "value": def_vals,
                        "lineStyle": {"color": "#ee6666", "width": 2},
                        "itemStyle": {"color": "#ee6666"},
                        "areaStyle": {"color": "#ee6666", "opacity": 0.15},
                    },
                    {
                        "name": "Nao-Defeituoso",
                        "value": clean_vals_radar,
                        "lineStyle": {"color": "#5470c6", "width": 2},
                        "itemStyle": {"color": "#5470c6"},
                        "areaStyle": {"color": "#5470c6", "opacity": 0.15},
                    },
                ],
            }
        ],
    }
    st_echarts(options=radar_opts, height="450px", key="radar", theme="streamlit")

with row3_2:
    # Treemap: Metric groups → individual metrics (size = median value, color = effect size)
    # Compute effect sizes (always using both classes)
    effect_data = {}
    for m in COMMON_METRICS:
        d = defective_df[m].drop_nulls().to_numpy()
        c = clean_df[m].drop_nulls().to_numpy()
        if len(d) > 5 and len(c) > 5:
            stat, _ = stats.mannwhitneyu(d, c, alternative="two-sided")
            r = abs(1 - (2 * stat) / (len(d) * len(c)))
            effect_data[m] = round(r, 3)
        else:
            effect_data[m] = 0.0

    tree_data = []
    for group_name, group_metrics in METRIC_GROUPS.items():
        children = []
        for m in group_metrics:
            med = float(all_filtered_ds[m].median()) if m in all_filtered_ds.columns else 0
            # Use log scale for size to avoid Halstead Effort dominating
            import math
            size = math.log1p(max(med, 0)) + 1
            children.append({
                "name": METRIC_LABELS.get(m, m)[:18],
                "value": [round(size, 2), effect_data.get(m, 0) * 100],
            })
        tree_data.append({"name": group_name, "children": children})

    eff_values = [v * 100 for v in effect_data.values() if v > 0]
    eff_min = min(eff_values) if eff_values else 0
    eff_max = max(eff_values) if eff_values else 30

    treemap_opts = {
        "title": {"text": "Metricas por Grupo (cor = efeito)", "left": "center", "top": 0},
        "tooltip": {
            "formatter": "{b}<br/>Mediana: {c0}<br/>Efeito: {c1}%"
        },
        "visualMap": {
            "type": "continuous",
            "min": round(eff_min, 1),
            "max": round(eff_max, 1),
            "inRange": {"color": ["#91cc75", "#fac858", "#ee6666"]},
            "dimension": 1,
            "calculable": True,
            "orient": "horizontal",
            "left": "center",
            "bottom": "0%",
            "text": ["Alto Efeito", "Baixo"],
        },
        "series": [{
            "type": "treemap",
            "data": tree_data,
            "visibleMin": 200,
            "roam": False,
            "visualDimension": 1,
            "levels": [
                {"itemStyle": {"borderColor": "#555", "borderWidth": 3, "gapWidth": 3},
                 "upperLabel": {"show": True, "height": 20, "color": "#fff"}},
                {"itemStyle": {"borderColor": "#aaa", "borderWidth": 1, "gapWidth": 1},
                 "emphasis": {"itemStyle": {"borderColor": "#333"}}},
            ],
        }],
    }
    st_echarts(options=treemap_opts, height="450px", key="treemap", theme="streamlit")

with row3_3:
    # Top metrics by effect size (horizontal bar)
    sorted_effects = sorted(effect_data.items(), key=lambda x: x[1], reverse=True)[:10]
    top_names = [METRIC_LABELS.get(m, m) for m, _ in sorted_effects]
    top_vals = [round(v, 4) for _, v in sorted_effects]

    bar_data_eff = []
    for v in top_vals:
        color = "#ee6666" if v > 0.25 else "#fac858" if v > 0.12 else "#91cc75"
        bar_data_eff.append({"value": round(v, 4), "itemStyle": {"color": color}})

    top_opts = {
        "title": {"text": "Top 10 — Tamanho do Efeito |r|", "left": "center", "top": 0},
        "toolbox": {"feature": {"saveAsImage": {}}},
        "tooltip": {"trigger": "axis", "formatter": "{b}<br/>|r| = {c}"},
        "grid": {"left": "30%", "right": "8%", "bottom": "5%", "top": "12%"},
        "xAxis": {"type": "value", "name": "|r|", "max": 0.5},
        "yAxis": {"type": "category", "data": top_names[::-1], "axisLabel": {"fontSize": 11}},
        "series": [{"type": "bar", "data": bar_data_eff[::-1], "label": {"show": True, "position": "right"}}],
    }
    st_echarts(options=top_opts, height="450px", key="top_effect", theme="streamlit")


# ==========================================
# ROW 4: Deep Dive — Metric Explorer
# ==========================================
with st.container(border=True):
    st.subheader(":material/touch_app: Exploracao Detalhada")
    st.caption(
        "Selecione um dataset para ver a comparacao de medianas entre modulos "
        "defeituosos e nao-defeituosos nas principais metricas."
    )

    row4_left, row4_right = st.columns(2)

    drill_ds = st.selectbox("Dataset para detalhamento:", options=selected_datasets if selected_datasets else DATASETS, key="drill_ds")

    with row4_left:
        # Scatter: x=CYCLOMATIC_COMPLEXITY, y=HALSTEAD_EFFORT, color=defective
        # Clip to p95 to avoid outlier distortion
        p95_x = float(filtered["CYCLOMATIC_COMPLEXITY"].quantile(0.95) or 50)
        p95_y = float(filtered["HALSTEAD_EFFORT"].quantile(0.95) or 100000)
        clipped = filtered.filter(
            (pl.col("CYCLOMATIC_COMPLEXITY") <= p95_x) & (pl.col("HALSTEAD_EFFORT") <= p95_y)
        )
        sample = clipped.sample(min(1500, clipped.height), seed=42)
        def_pts = sample.filter(pl.col("defective") == 1).select("CYCLOMATIC_COMPLEXITY", "HALSTEAD_EFFORT").to_numpy().tolist()
        clean_pts = sample.filter(pl.col("defective") == 0).select("CYCLOMATIC_COMPLEXITY", "HALSTEAD_EFFORT").to_numpy().tolist()

        scatter_opts = {
            "title": {"text": "Complexidade vs Esforco Halstead", "left": "center", "top": 0},
            "tooltip": {
                "trigger": "item",
            },
            "legend": {"bottom": 0},
            "xAxis": {"name": "Compl. Ciclomatica", "type": "value"},
            "yAxis": {"name": "Halstead Effort", "type": "value"},
            "series": [
                {
                    "type": "scatter",
                    "name": "Nao-Defeituoso",
                    "data": clean_pts,
                    "symbolSize": 5,
                    "itemStyle": {"color": "rgba(84,112,198,0.35)"},
                },
                {
                    "type": "scatter",
                    "name": "Defeituoso",
                    "data": def_pts,
                    "symbolSize": 6,
                    "itemStyle": {"color": "rgba(238,102,102,0.65)"},
                },
            ],
        }
        st_echarts(options=scatter_opts, height="450px", key="drill_scatter", theme="streamlit")

    with row4_right:
        ds_subset = filtered.filter(pl.col("dataset") == drill_ds)
        metrics_to_show = ["CYCLOMATIC_COMPLEXITY", "HALSTEAD_EFFORT", "LOC_TOTAL", "DESIGN_COMPLEXITY", "ESSENTIAL_COMPLEXITY"]

        medians_def = []
        medians_clean = []
        for m in metrics_to_show:
            d_med = float(ds_subset.filter(pl.col("defective") == 1)[m].median() or 0)
            c_med = float(ds_subset.filter(pl.col("defective") == 0)[m].median() or 0)
            medians_def.append(round(d_med, 1))
            medians_clean.append(round(c_med, 1))

        detail_opts = {
            "title": {"text": f"{drill_ds} — Mediana por Classe", "left": "center", "top": 0},
            "tooltip": {"trigger": "axis"},
            "legend": {"bottom": "0"},
            "grid": {"left": "3%", "right": "4%", "bottom": "12%", "containLabel": True},
            "xAxis": {"type": "category", "data": [METRIC_LABELS.get(m, m)[:14] for m in metrics_to_show]},
            "yAxis": {"type": "value", "name": "Mediana"},
            "series": [
                {"name": "Defeituoso", "type": "bar", "data": medians_def, "itemStyle": {"color": "#ee6666"}},
                {"name": "Nao-Defeituoso", "type": "bar", "data": medians_clean, "itemStyle": {"color": "#5470c6"}},
            ],
        }
        st_echarts(options=detail_opts, height="450px", key="drill_detail", theme="streamlit")


# ==========================================
# ROW 5: Statistical Insights
# ==========================================
st.subheader(":material/query_stats: Insights Estatisticos")
st.caption("Correlacao, distribuicao e testes estatisticos para as metricas selecionadas.")

row5_1, row5_2, row5_3, row5_4 = st.columns(4)

with row5_1:
    # Heatmap: Dataset × Metric Group (avg defect rate by group)
    heatmap_data = []
    group_names = list(METRIC_GROUPS.keys())
    for i, ds_name in enumerate(selected_datasets if selected_datasets else DATASETS):
        ds_sub = df.filter(pl.col("dataset") == ds_name)
        for j, (gname, gmetrics) in enumerate(METRIC_GROUPS.items()):
            # Correlation of group average with defective
            group_avg = ds_sub.select(gmetrics).mean_horizontal()
            if group_avg is not None:
                corr = float(np.corrcoef(group_avg.drop_nulls().to_numpy(),
                             ds_sub["defective"][:len(group_avg.drop_nulls())].to_numpy())[0, 1])
            else:
                corr = 0
            heatmap_data.append([j, i, round(abs(corr), 3)])

    ds_list_heat = selected_datasets if selected_datasets else DATASETS
    heat_max = max([d[2] for d in heatmap_data]) if heatmap_data else 0.5

    heatmap_opts = {
        "title": {"text": "Correlacao Grupo vs Defeitos", "left": "center", "top": 0},
        "tooltip": {"position": "top"},
        "grid": {"height": "55%", "top": "15%", "bottom": "22%"},
        "xAxis": {"type": "category", "data": group_names, "axisLabel": {"rotate": 20, "interval": 0, "fontSize": 10}},
        "yAxis": {"type": "category", "data": ds_list_heat},
        "visualMap": {
            "min": 0, "max": round(heat_max, 2),
            "calculable": True, "orient": "horizontal", "left": "center", "bottom": "0%",
            "inRange": {"color": ["#e0f3f8", "#4575b4"]},
        },
        "series": [{"type": "heatmap", "data": heatmap_data, "label": {"show": True, "fontSize": 10},
                    "emphasis": {"itemStyle": {"shadowBlur": 10}}}],
    }
    st_echarts(options=heatmap_opts, height="420px", key="heatmap", theme="streamlit")

with row5_2:
    # Boxplot: Selected metric per dataset
    box_metric = active_metrics[0] if active_metrics else "CYCLOMATIC_COMPLEXITY"
    box_data = []
    for ds_name in (selected_datasets if selected_datasets else DATASETS):
        vals = filtered.filter(pl.col("dataset") == ds_name)[box_metric].drop_nulls()
        if vals.is_empty():
            box_data.append([0, 0, 0, 0, 0])
            continue
        q1 = float(vals.quantile(0.25))
        q2 = float(vals.median())
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1
        low = max(float(vals.min()), q1 - 1.5 * iqr)
        high = min(float(vals.max()), q3 + 1.5 * iqr)
        box_data.append([round(low, 1), round(q1, 1), round(q2, 1), round(q3, 1), round(high, 1)])

    box_opts = {
        "title": {"text": METRIC_LABELS.get(box_metric, box_metric), "left": "center", "top": 0},
        "tooltip": {"trigger": "item"},
        "grid": {"left": "10%", "right": "10%", "bottom": "10%", "top": "15%"},
        "xAxis": {"type": "category", "data": selected_datasets if selected_datasets else DATASETS},
        "yAxis": {"type": "value"},
        "series": [{"type": "boxplot", "data": box_data, "itemStyle": {"color": "#5470c6", "borderColor": "#5470c6"}}],
    }
    st_echarts(options=box_opts, height="420px", key="boxplot", theme="streamlit")

with row5_3:
    # Pie: Class distribution
    pie_opts = {
        "title": {"text": "Distribuicao de Classes", "left": "center", "top": 0},
        "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
        "series": [{
            "type": "pie",
            "radius": ["40%", "70%"],
            "avoidLabelOverlap": True,
            "itemStyle": {"borderRadius": 10, "borderColor": "#fff", "borderWidth": 2},
            "label": {"show": True, "formatter": "{b}: {d}%"},
            "emphasis": {"label": {"show": True, "fontSize": 14, "fontWeight": "bold"}},
            "data": [
                {"name": "Defeituoso", "value": n_def, "itemStyle": {"color": "#ee6666"}},
                {"name": "Nao-Defeituoso", "value": n_clean, "itemStyle": {"color": "#5470c6"}},
            ],
        }],
    }
    st_echarts(options=pie_opts, height="420px", key="pie", theme="streamlit")

with row5_4:
    # Gauge: Overall defect rate
    gauge_opts = {
        "title": {"text": "Taxa Global de Defeitos", "left": "center", "top": 0},
        "series": [{
            "type": "gauge",
            "startAngle": 180,
            "endAngle": 0,
            "min": 0,
            "max": 100,
            "pointer": {"show": True},
            "progress": {"show": True, "overlap": False, "roundCap": True},
            "axisLine": {"lineStyle": {"width": 18}},
            "axisTick": {"show": False},
            "splitLine": {"show": False},
            "axisLabel": {"show": False},
            "detail": {"valueAnimation": True, "formatter": "{value}%", "fontSize": 20, "offsetCenter": [0, "60%"]},
            "data": [{"value": round(defect_rate, 1), "name": "Defeitos",
                      "itemStyle": {"color": "#ee6666" if defect_rate > 15 else "#fac858" if defect_rate > 10 else "#91cc75"}}],
        }],
    }
    st_echarts(options=gauge_opts, height="420px", key="gauge", theme="streamlit")

# --- Data Preview ---
with st.expander("Dados brutos", icon=":material/table_view:"):
    st.dataframe(filtered.head(200).to_pandas(), use_container_width=True)
