import numpy as np
import pandas as pd


# Map features -> actionable recommendation “cards”
FEATURE_CARDS = {
    "electronics_share": {
        "title": "Electronics unusually high vs similar buildings",
        "action": "Audit always-on devices, enable sleep/hibernate, use smart plugs/power strips overnight.",
        "category": "electronics",
    },
    "hvac_share": {
        "title": "HVAC unusually high vs similar buildings",
        "action": "Check schedules/setpoints, filter maintenance, and envelope leakage; consider zoning/controls tuning.",
        "category": "hvac",
    },
    "peak_to_offpeak_ratio": {
        "title": "Peak-time usage unusually high vs similar buildings",
        "action": "Shift flexible loads (EV, dishwasher, water heating, laundry) away from 18–22 when possible.",
        "category": "timing",
    },
    "weekend_weekday_ratio": {
        "title": "Weekend load is atypical for your building type cluster",
        "action": "Review weekend schedules (HVAC/lighting/equipment) and implement setbacks or shutdown policies.",
        "category": "timing",
    },
    "mean_ramp_kw": {
        "title": "Load is spiky vs similar buildings",
        "action": "Investigate short-cycling or synchronized starts; stagger schedules and check control loops.",
        "category": "stability",
    },
    "base_kw": {
        "title": "Baseload unusually high vs similar buildings",
        "action": "Look for idle/standby loads (electronics, lighting after-hours, pumps/fans); implement shutoff schedules.",
        "category": "idle",
    },
    "load_factor": {
        "title": "Load factor differs from peers (inefficient peakiness or flat high base)",
        "action": "If peak-driven: shift/limit peaks; if flat-high: hunt for constant loads and optimize setpoints.",
        "category": "profile",
    },
    "ev_share": {
        "title": "EV charging share is high vs peers",
        "action": "Prefer overnight charging windows and reduce peak-hour charging; consider charger scheduling.",
        "category": "ev",
    },
    "hotwater_share": {
        "title": "Hot water energy share is high vs peers",
        "action": "Check water heater setpoint, recirculation timing, and usage schedules; consider heat-pump retrofit.",
        "category": "hot_water",
    },
    "lighting_share": {
        "title": "Lighting share is high vs peers",
        "action": "Add occupancy/daylight controls and tighten after-hours lighting schedules.",
        "category": "lighting",
    },
}


def severity_from_kmeans(dist_to_own: float, silhouette: float | None = None):
    """
    KMeans-governed severity:
    - Primary: distance-to-own-centroid.
    - Secondary: silhouette (low/negative => model uncertainty / atypical).
    """
    # distance bands are intentionally simple; they become meaningful once you view dist distribution
    if dist_to_own >= 2.0:
        sev = "high"
    elif dist_to_own >= 1.2:
        sev = "medium"
    else:
        sev = "low"

    note = ""
    if silhouette is not None and silhouette < 0.10:
        note = "Low silhouette suggests this building is borderline/atypical; treat findings as audit hints."
        # bump severity one step when the model itself is unsure
        if sev == "low":
            sev = "medium"
        elif sev == "medium" and silhouette < 0.0:
            sev = "high"

    return sev, note


def top_contributing_features(building_row: pd.Series,
                             centroid_row: pd.Series,
                             feature_cols: list[str],
                             scaler,
                             top_k: int = 5):
    """
    Contribution = |z_i(building) - z_i(centroid)| in standardized feature space.
    This makes the recommendations governed by KMeans centroid geometry.
    """
    x = building_row[feature_cols].to_numpy(dtype=float).reshape(1, -1)
    c = centroid_row[feature_cols].to_numpy(dtype=float).reshape(1, -1)

    zx = scaler.transform(x)
    zc = scaler.transform(c)
    contrib = np.abs(zx - zc).ravel()

    order = np.argsort(-contrib)[:top_k]
    out = []
    for idx in order:
        out.append({
            "feature": feature_cols[idx],
            "contrib_z": float(contrib[idx]),
            "building_value": float(x.ravel()[idx]),
            "centroid_value": float(c.ravel()[idx]),
        })
    return pd.DataFrame(out)


def make_kmeans_governed_recommendations(building_id: str,
                                        building_row: pd.Series,
                                        centroids_raw: pd.DataFrame,
                                        dist_own_df: pd.DataFrame,
                                        sil_df: pd.DataFrame,
                                        scaler,
                                        feature_cols: list[str],
                                        top_k_features: int = 5):
    """
    Output: recs_df, contrib_df
    recs_df is driven by top centroid-distance contributors, not thresholds.
    """
    cluster = int(building_row["cluster"])
    centroid_row = centroids_raw[centroids_raw["cluster"] == cluster].iloc[0]

    dist_to_own = float(dist_own_df[dist_own_df["building_id"] == building_id]["dist_to_own_centroid"].iloc[0])

    sil_val = None
    if building_id in set(sil_df["building_id"]):
        sil_val = float(sil_df[sil_df["building_id"] == building_id]["silhouette"].iloc[0])

    sev, sev_note = severity_from_kmeans(dist_to_own, sil_val)

    contrib_df = top_contributing_features(
        building_row=building_row,
        centroid_row=centroid_row,
        feature_cols=feature_cols,
        scaler=scaler,
        top_k=top_k_features,
    )

    recs = []
    for _, r in contrib_df.iterrows():
        feat = r["feature"]
        if feat not in FEATURE_CARDS:
            continue
        card = FEATURE_CARDS[feat]
        recs.append({
            "severity": sev,  # governed by kmeans distance; same severity across cards for that building
            "title": card["title"],
            "action": card["action"],
            "driver_feature": feat,
            "driver_contrib_z": float(r["contrib_z"]),
            "metric": f"{feat}: building={r['building_value']:.3f}, centroid={r['centroid_value']:.3f}",
            "note": sev_note,
        })

    # If nothing mapped, still return something meaningful
    if not recs:
        recs.append({
            "severity": sev,
            "title": "Building differs from its cluster centroid",
            "action": "Inspect the top contributing features (shown below) and review schedules/controls accordingly.",
            "driver_feature": "",
            "driver_contrib_z": 0.0,
            "metric": f"dist_to_own_centroid={dist_to_own:.3f}",
            "note": sev_note,
        })

    recs_df = pd.DataFrame(recs).sort_values("driver_contrib_z", ascending=False)
    return recs_df.reset_index(drop=True), contrib_df, {"cluster": cluster, "dist_to_own_centroid": dist_to_own, "silhouette": sil_val}
