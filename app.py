# src/app.py
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from recommend import make_kmeans_governed_recommendations


# ----------------------------
# Page + global plot settings
# ----------------------------
st.set_page_config(
    page_title="KMeans Energy Recommender",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light mode plots
pio.templates.default = "plotly_white"


# ----------------------------
# Styling (CSS) - LIGHT MODE
# ----------------------------
def inject_css_light():
    st.markdown(
        """
        <style>
          /* Light app palette */
          :root{
            --app-bg: #F6F7FB;
            --sidebar-bg: #FFFFFF;
            --card-bg: #FFFFFF;
            --text: rgba(17,24,39,0.92);
            --muted: rgba(107,114,128,0.95);
            --border: rgba(17,24,39,0.10);
            --shadow: 0 10px 30px rgba(17,24,39,0.08);
            --grid: rgba(17,24,39,0.10);
            --accent: #6366F1;
          }

          /* App background + typography */
          .stApp { background: var(--app-bg); }
          html, body, [class*="css"]  {
            font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
            color: var(--text);
          }

          /* Reduce top padding */
          .block-container { padding-top: 1.2rem; }

          /* Sidebar */
          section[data-testid="stSidebar"] {
            background: var(--sidebar-bg);
            border-right: 1px solid var(--border);
          }
          section[data-testid="stSidebar"] * { color: var(--text); }

          /* Headings + text */
          h1, h2, h3 { color: var(--text); }
          p, li, div { color: rgba(17,24,39,0.88); }

          /* Metric cards */
          div[data-testid="stMetric"] {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 14px 14px 10px 14px;
            box-shadow: var(--shadow);
          }
          div[data-testid="stMetric"] label { color: rgba(107,114,128,0.95) !important; }

          /* Dataframes */
          div[data-testid="stDataFrame"] {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 6px;
            box-shadow: var(--shadow);
          }

          /* Card helper */
          .card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 14px 14px 10px 14px;
            margin-bottom: 12px;
            box-shadow: var(--shadow);
          }
          .muted { color: var(--muted); font-size: 0.95rem; }

          .badge {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.85rem;
            border: 1px solid var(--border);
            background: rgba(17,24,39,0.04);
            margin-right: 8px;
            color: rgba(17,24,39,0.86);
          }

          /* Severity badges (light-friendly) */
          .sev-high { background: rgba(239,68,68,0.12); border-color: rgba(239,68,68,0.30); }
          .sev-med  { background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.35); }
          .sev-low  { background: rgba(34,197,94,0.12); border-color: rgba(34,197,94,0.30); }

          /* Hide Streamlit footer */
          footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css_light()


# ----------------------------
# Data/model loading
# ----------------------------
@st.cache_data
def load_tables():
    segmented = pd.read_csv("artifacts/building_segments.csv")          # features + cluster
    scores = pd.read_csv("artifacts/pca_scores_5d.csv")                 # PC1..PC5 + cluster
    prof = pd.read_csv("artifacts/cluster_profiles.csv")                # cluster mean features
    sil = pd.read_csv("artifacts/silhouette_samples.csv")               # silhouette + cluster
    k_sweep = pd.read_csv("artifacts/k_sweep.csv")
    pca_ev = pd.read_csv("artifacts/pca_ev_5pcs.csv")
    centroids_raw = pd.read_csv("artifacts/cluster_centroids_raw.csv")
    dist_own = pd.read_csv("artifacts/dist_to_own_centroid.csv")
    dist_all = pd.read_csv("artifacts/dist_to_centroids.csv")
    return segmented, scores, prof, sil, k_sweep, pca_ev, centroids_raw, dist_own, dist_all


@st.cache_resource
def load_models():
    scaler = joblib.load("artifacts/scaler.joblib")
    pca = joblib.load("artifacts/pca_5pc.joblib")
    km = joblib.load("artifacts/kmeans.joblib")
    return scaler, pca, km


segmented, scores, prof, sil, k_sweep, pca_ev, centroids_raw, dist_own, dist_all = load_tables()
scaler, pca, km = load_models()


# Basic sanity
required_cols = {
    "segmented": {"building_id", "cluster"},
    "scores": {"building_id", "cluster", "PC1", "PC2", "PC3"},
    "sil": {"building_id", "cluster", "silhouette"},
    "dist_own": {"building_id", "cluster", "dist_to_own_centroid"},
}
for name, cols in required_cols.items():
    df = {"segmented": segmented, "scores": scores, "sil": sil, "dist_own": dist_own}[name]
    missing = cols - set(df.columns)
    if missing:
        st.error(f"Missing columns in {name}: {sorted(missing)}")
        st.stop()


FEATURE_COLS = [c for c in segmented.columns if c not in ["building_id", "cluster"]]


# ----------------------------
# Cluster colors (consistent!)
# ----------------------------
def make_cluster_color_map(cluster_ids):
    palette = px.colors.qualitative.Dark24
    cids = sorted([int(c) for c in set(cluster_ids)])
    cmap = {}
    for i, c in enumerate(cids):
        cmap[str(c)] = palette[i % len(palette)]
    return cmap


cluster_color_map = make_cluster_color_map(segmented["cluster"].unique())


def with_cluster_str(df, col="cluster"):
    d = df.copy()
    d["cluster_str"] = d[col].astype(int).astype(str)
    return d


scores_c = with_cluster_str(scores)
sil_c = with_cluster_str(sil)
dist_own_c = with_cluster_str(dist_own)


# ----------------------------
# Plot defaults helper
# ----------------------------
TRANSPARENT = "rgba(0,0,0,0)"
GRID = "rgba(17,24,39,0.10)"
TEXT = "rgba(17,24,39,0.90)"
MUTED = "rgba(107,114,128,0.95)"

def polish(fig, height=None, showlegend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=TRANSPARENT,
        font=dict(color=TEXT),
        showlegend=showlegend,
        xaxis=dict(gridcolor=GRID, zeroline=False, title_font=dict(color=TEXT), tickfont=dict(color=TEXT)),
        yaxis=dict(gridcolor=GRID, zeroline=False, title_font=dict(color=TEXT), tickfont=dict(color=TEXT)),
    )
    return fig


# ----------------------------
# Header
# ----------------------------
st.markdown(
    """
    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:flex-end; gap:16px;">
        <div>
          <div style="font-size:1.5rem; font-weight:800; color:rgba(17,24,39,0.92);">
            KMeans-Governed Building Energy Recommender
          </div>
          <div class="muted">
            Recommendations are driven by cluster assignment + distance-to-centroid + top feature contributions.
          </div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ----------------------------
# Sidebar controls
# ----------------------------
with st.sidebar:
    st.markdown("### Selection")
    building_id = st.selectbox("Building", sorted(segmented["building_id"].unique()))

    st.markdown("### Recommendation controls")
    top_k_features = st.slider("Top contributing features", 3, 10, 6, 1)
    show_diagnostics = st.checkbox("Show diagnostics tab", value=True)

    st.markdown("### Plot controls")
    show_centroids = st.checkbox("Show centroid markers (PCA plots)", value=True)
    point_opacity = st.slider("Point opacity", 0.10, 1.00, 0.75, 0.05)


# Selected building rows
b_row = segmented[segmented["building_id"] == building_id].iloc[0]
b_cluster = int(b_row["cluster"])

b_dist = float(dist_own[dist_own["building_id"] == building_id]["dist_to_own_centroid"].iloc[0])
b_sil = float(sil[sil["building_id"] == building_id]["silhouette"].iloc[0])


# Recommendations + explanations (KMeans-governed)
recs_df, contrib_df, meta = make_kmeans_governed_recommendations(
    building_id=building_id,
    building_row=b_row,
    centroids_raw=centroids_raw,
    dist_own_df=dist_own,
    sil_df=sil,
    scaler=scaler,
    feature_cols=FEATURE_COLS,
    top_k_features=top_k_features,
)


# ----------------------------
# KPI strip
# ----------------------------
k1, k2, k3, k4 = st.columns([1, 1, 1, 1])
k1.metric("Building", building_id)
k2.metric("Cluster", str(b_cluster))
k3.metric("Distance to centroid", f"{b_dist:.3f}")
k4.metric("Silhouette", f"{b_sil:.3f}")


# ----------------------------
# Tabs
# ----------------------------
tabs = ["Overview", "Recommendations", "Clusters"]
if show_diagnostics:
    tabs.append("Diagnostics")

tab_overview, tab_recs, tab_clusters, *rest = st.tabs(tabs)
tab_diag = rest[0] if show_diagnostics else None


# ----------------------------
# Overview tab
# ----------------------------
with tab_overview:
    c1, c2 = st.columns([0.52, 0.48], gap="large")

    with c1:
        st.markdown("#### Top drivers (centroid distance)")

        dplot = contrib_df.sort_values("contrib_z", ascending=True).copy()
        fig_contrib = px.bar(
            dplot,
            x="contrib_z",
            y="feature",
            orientation="h",
            title=None,
        )
        fig_contrib.update_layout(xaxis=dict(title="|z - z_centroid|"), yaxis=dict(title=""))
        polish(fig_contrib, height=360, showlegend=False)
        st.plotly_chart(fig_contrib, use_container_width=True)

        st.markdown("#### Building vs centroid (drivers only)")
        fig_cmp = go.Figure()
        fig_cmp.add_bar(
            x=contrib_df["feature"],
            y=contrib_df["building_value"],
            name="Building",
            marker_color="rgba(17,24,39,0.80)",
        )
        fig_cmp.add_bar(
            x=contrib_df["feature"],
            y=contrib_df["centroid_value"],
            name="Centroid",
            marker_color="rgba(99,102,241,0.85)",
        )
        fig_cmp.update_layout(
            barmode="group",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(title="", tickangle=-25),
            yaxis=dict(title="Raw value"),
        )
        polish(fig_cmp, height=360, showlegend=True)
        st.plotly_chart(fig_cmp, use_container_width=True)

    with c2:
        st.markdown("#### Quick summary")
        sev = recs_df["severity"].iloc[0] if len(recs_df) else "low"
        sev_class = {"high": "sev-high", "medium": "sev-med", "low": "sev-low"}.get(sev, "sev-low")

        st.markdown(
            f"""
            <div class="card">
              <span class="badge {sev_class}">Severity: {sev.upper()}</span>
              <span class="badge">Cluster: {b_cluster}</span>
              <span class="badge">Dist: {b_dist:.3f}</span>
              <span class="badge">Sil: {b_sil:.3f}</span>
              <div style="margin-top:10px;" class="muted">
                Severity is governed by KMeans distance-to-centroid (and optionally silhouette note).
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Distances to all centroids")
        da = dist_all[dist_all["building_id"] == building_id].iloc[0].to_dict()
        dcols = [c for c in da.keys() if c.startswith("d_cluster_")]
        ddf = pd.DataFrame(
            {
                "cluster_str": [c.split("_")[-1] for c in dcols],
                "distance": [float(da[c]) for c in dcols],
            }
        ).sort_values("distance")

        fig_d = px.bar(
            ddf,
            x="cluster_str",
            y="distance",
            color="cluster_str",
            color_discrete_map=cluster_color_map,
            title=None,
        )
        fig_d.update_layout(xaxis=dict(title="Cluster"), yaxis=dict(title="Distance"))
        polish(fig_d, height=420, showlegend=False)
        st.plotly_chart(fig_d, use_container_width=True)


# ----------------------------
# Recommendations tab
# ----------------------------
with tab_recs:
    st.markdown("#### Recommendation cards")

    if recs_df.empty:
        st.info("No recommendations generated.")
    else:
        for _, r in recs_df.head(6).iterrows():
            sev = str(r.get("severity", "low")).lower()
            sev_class = {"high": "sev-high", "medium": "sev-med", "low": "sev-low"}.get(sev, "sev-low")
            title = r.get("title", "")
            action = r.get("action", "")
            metric = r.get("metric", "")
            note = r.get("note", "")

            st.markdown(
                f"""
                <div class="card">
                  <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px;">
                    <div style="font-weight:800; font-size:1.05rem; color:rgba(17,24,39,0.92);">{title}</div>
                    <span class="badge {sev_class}">{sev.upper()}</span>
                  </div>
                  <div style="margin-top:8px; color:rgba(17,24,39,0.88);">{action}</div>
                  <div class="muted" style="margin-top:10px;">{metric}</div>
                  {"<div class='muted' style='margin-top:6px;'>" + note + "</div>" if isinstance(note, str) and note else ""}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("See raw tables (recs + contributions)", expanded=False):
        st.markdown("**Recommendations table**")
        st.dataframe(recs_df, use_container_width=True, hide_index=True)
        st.markdown("**Contribution table**")
        st.dataframe(contrib_df, use_container_width=True, hide_index=True)


# ----------------------------
# Clusters tab
# ----------------------------
with tab_clusters:
    st.markdown("#### PCA view (consistent cluster colors)")

    fig_sc = px.scatter(
        scores_c,
        x="PC1",
        y="PC2",
        color="cluster_str",
        color_discrete_map=cluster_color_map,
        hover_data=["building_id"],
        title=None,
        opacity=point_opacity,
    )
    fig_sc.update_traces(marker=dict(size=8, line=dict(width=0)))
    fig_sc.update_layout(legend_title_text="Cluster")
    polish(fig_sc, height=520, showlegend=True)

    # Selected building marker (light-friendly)
    sel = scores[scores["building_id"] == building_id].iloc[0]
    fig_sc.add_scatter(
        x=[sel["PC1"]],
        y=[sel["PC2"]],
        mode="markers",
        marker=dict(size=16, symbol="x", color="black", line=dict(width=2, color="black")),
        name="Selected",
        showlegend=True,
        hoverinfo="skip",
    )

    # Centroids in PCA space (mean of scores per cluster)
    if show_centroids:
        cent = scores.groupby("cluster")[["PC1", "PC2"]].mean().reset_index()
        cent["cluster_str"] = cent["cluster"].astype(int).astype(str)
        fig_sc.add_scatter(
            x=cent["PC1"],
            y=cent["PC2"],
            mode="markers+text",
            marker=dict(
                size=14,
                symbol="star",
                color=[cluster_color_map[c] for c in cent["cluster_str"]],
                line=dict(width=1, color="rgba(17,24,39,0.35)"),
            ),
            text=cent["cluster_str"],
            textposition="top center",
            name="Centroids",
            hoverinfo="skip",
            showlegend=False,
        )

    st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("#### Cluster quality / separation")
    cA, cB = st.columns([0.55, 0.45], gap="large")

    with cA:
        fig_silh = px.violin(
            sil_c,
            x="cluster_str",
            y="silhouette",
            color="cluster_str",
            color_discrete_map=cluster_color_map,
            box=True,
            points="all",
            title=None,
        )
        fig_silh.update_layout(xaxis=dict(title="Cluster"), yaxis=dict(title="Silhouette"))
        polish(fig_silh, height=420, showlegend=False)
        st.plotly_chart(fig_silh, use_container_width=True)

    with cB:
        fig_dist = px.box(
            dist_own_c,
            x="cluster_str",
            y="dist_to_own_centroid",
            color="cluster_str",
            color_discrete_map=cluster_color_map,
            points="all",
            title=None,
        )
        fig_dist.update_layout(xaxis=dict(title="Cluster"), yaxis=dict(title="Distance to centroid"))
        polish(fig_dist, height=420, showlegend=False)
        st.plotly_chart(fig_dist, use_container_width=True)


# ----------------------------
# Diagnostics tab (optional)
# ----------------------------
if tab_diag is not None:
    with tab_diag:
        st.markdown("#### PCA explained variance")
        fig_ev = go.Figure()
        fig_ev.add_bar(x=pca_ev["pc"], y=pca_ev["explained_variance_ratio"], name="EVR")
        fig_ev.add_scatter(x=pca_ev["pc"], y=pca_ev["cumulative"], mode="lines+markers", name="Cumulative")
        fig_ev.update_layout(
            xaxis=dict(title="PC"),
            yaxis=dict(title="Explained variance", range=[0, 1.05]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        polish(fig_ev, height=360, showlegend=True)
        st.plotly_chart(fig_ev, use_container_width=True)

        st.markdown("#### K sweep")
        c1, c2 = st.columns(2, gap="large")

        with c1:
            fig_k1 = px.line(k_sweep, x="k", y="silhouette", markers=True, title=None)
            fig_k1.update_layout(yaxis=dict(title="Mean silhouette"), xaxis=dict(title="k"))
            polish(fig_k1, height=320, showlegend=False)
            st.plotly_chart(fig_k1, use_container_width=True)

        with c2:
            fig_k2 = px.line(k_sweep, x="k", y="inertia", markers=True, title=None)
            fig_k2.update_layout(yaxis=dict(title="Inertia"), xaxis=dict(title="k"))
            polish(fig_k2, height=320, showlegend=False)
            st.plotly_chart(fig_k2, use_container_width=True)
