from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from experiments.evaluate_dca import build_labels, detect_label_config


DROP_COLUMNS = {"id", "label", "attack_cat"}


@dataclass(frozen=True)
class FeatureSemantics:
    conceptual_group: str
    candidate_signal: str
    rationale: str


UNSW_SEMANTICS: dict[str, FeatureSemantics] = {
    "dur": FeatureSemantics(
        "flow_stability",
        "safe_candidate",
        "Record duration; longer flows can indicate stable sessions, but must be checked empirically.",
    ),
    "rate": FeatureSemantics(
        "flow_intensity",
        "danger_candidate",
        "Packets per second; high values indicate intense traffic.",
    ),
    "sload": FeatureSemantics(
        "flow_intensity",
        "danger_candidate",
        "Source bits per second; high values indicate high source-side load.",
    ),
    "dload": FeatureSemantics(
        "flow_stability",
        "safe_candidate",
        "Destination bits per second; higher response traffic can indicate bidirectional/stable flows.",
    ),
    "spkts": FeatureSemantics(
        "flow_stability",
        "safe_candidate",
        "Source-to-destination packet count; used as stability evidence if higher in benign traffic.",
    ),
    "dpkts": FeatureSemantics(
        "flow_stability",
        "safe_candidate",
        "Destination-to-source packet count; used as stability evidence if higher in benign traffic.",
    ),
    "ct_srv_src": FeatureSemantics(
        "connection_concentration",
        "danger_candidate",
        "Connections with the same service and source address in the recent window.",
    ),
    "ct_srv_dst": FeatureSemantics(
        "connection_concentration",
        "danger_candidate",
        "Connections with the same service and destination address in the recent window.",
    ),
    "ct_dst_ltm": FeatureSemantics(
        "connection_concentration",
        "danger_candidate",
        "Connections to the same destination in the recent window.",
    ),
    "ct_src_ltm": FeatureSemantics(
        "connection_concentration",
        "danger_candidate",
        "Connections from the same source in the recent window.",
    ),
    "ct_src_dport_ltm": FeatureSemantics(
        "connection_concentration",
        "danger_candidate",
        "Connections from the same source to the same destination port in the recent window.",
    ),
    "ct_dst_sport_ltm": FeatureSemantics(
        "connection_concentration",
        "danger_candidate",
        "Connections to the same destination from the same source port in the recent window.",
    ),
    "ct_dst_src_ltm": FeatureSemantics(
        "connection_concentration",
        "danger_candidate",
        "Connections between the same source and destination in the recent window.",
    ),
    "ct_state_ttl": FeatureSemantics(
        "connection_context",
        "danger_candidate",
        "Count for state/TTL combinations; high values can indicate repeated abnormal context.",
    ),
    "is_ftp_login": FeatureSemantics(
        "discrete_event",
        "pamp_candidate",
        "Binary indicator of FTP login with user/password.",
    ),
    "ct_ftp_cmd": FeatureSemantics(
        "discrete_event",
        "pamp_candidate",
        "Number of flows with FTP commands.",
    ),
    "is_sm_ips_ports": FeatureSemantics(
        "discrete_event",
        "pamp_candidate",
        "Binary indicator where source and destination IPs/ports match; conceptually unusual, but empirical support is required.",
    ),
    "ct_flw_http_mthd": FeatureSemantics(
        "discrete_event",
        "pamp_candidate",
        "Number of flows with HTTP methods such as GET/POST.",
    ),
    "proto": FeatureSemantics(
        "categorical_context",
        "antigen_or_context",
        "Protocol category; more suitable for antigen/context than direct numeric signal.",
    ),
    "service": FeatureSemantics(
        "categorical_context",
        "antigen_or_context",
        "Service category; more suitable for antigen/context than direct numeric signal.",
    ),
    "state": FeatureSemantics(
        "categorical_context",
        "safe_or_danger_by_category",
        "Connection state; specific states can indicate stable or risky contexts.",
    ),
}


CIC_SEMANTICS: dict[str, FeatureSemantics] = {
    "Destination Port": FeatureSemantics(
        "categorical_context",
        "antigen_or_context",
        "Destination service endpoint; more suitable as antigen/context than as a continuous signal.",
    ),
    "Flow Duration": FeatureSemantics(
        "flow_stability",
        "safe_candidate",
        "Flow duration; longer flows can indicate stable sessions, but empirical direction must be checked.",
    ),
    "Flow Bytes/s": FeatureSemantics(
        "flow_intensity",
        "danger_candidate",
        "Byte rate; high values indicate high traffic intensity.",
    ),
    "Flow Packets/s": FeatureSemantics(
        "flow_intensity",
        "danger_candidate",
        "Packet rate; high values indicate intense traffic.",
    ),
    "Fwd Packets/s": FeatureSemantics(
        "flow_intensity",
        "danger_candidate",
        "Forward packet rate; high values indicate intense source-to-destination traffic.",
    ),
    "Bwd Packets/s": FeatureSemantics(
        "flow_intensity",
        "danger_candidate",
        "Backward packet rate; high values indicate intense destination-to-source traffic.",
    ),
    "Total Fwd Packets": FeatureSemantics(
        "flow_volume",
        "danger_candidate",
        "Forward packet count; high values can indicate abnormal volume.",
    ),
    "Total Backward Packets": FeatureSemantics(
        "flow_volume",
        "safe_candidate",
        "Backward packet count; response traffic may indicate bidirectional/stable communication.",
    ),
    "Total Length of Fwd Packets": FeatureSemantics(
        "flow_volume",
        "danger_candidate",
        "Forward byte volume; high values can indicate abusive source-side traffic.",
    ),
    "Total Length of Bwd Packets": FeatureSemantics(
        "flow_volume",
        "safe_candidate",
        "Backward byte volume; response traffic may indicate bidirectional/stable communication.",
    ),
    "Subflow Fwd Packets": FeatureSemantics(
        "flow_volume",
        "danger_candidate",
        "Forward subflow packet count; high values can indicate abnormal source-side volume.",
    ),
    "Subflow Fwd Bytes": FeatureSemantics(
        "flow_volume",
        "danger_candidate",
        "Forward subflow byte count; high values can indicate abnormal source-side volume.",
    ),
    "Subflow Bwd Packets": FeatureSemantics(
        "flow_volume",
        "safe_candidate",
        "Backward subflow packet count; response traffic may indicate bidirectional/stable communication.",
    ),
    "Subflow Bwd Bytes": FeatureSemantics(
        "flow_volume",
        "safe_candidate",
        "Backward subflow byte count; response traffic may indicate bidirectional/stable communication.",
    ),
    "Fwd Packet Length Max": FeatureSemantics(
        "packet_size",
        "danger_candidate",
        "Large forward packet sizes can indicate abnormal payload transfer.",
    ),
    "Fwd Packet Length Min": FeatureSemantics(
        "packet_size",
        "review",
        "Minimum packet size is contextual and needs empirical support.",
    ),
    "Fwd Packet Length Mean": FeatureSemantics(
        "packet_size",
        "danger_candidate",
        "Mean forward packet size; high values can indicate abnormal forward payload.",
    ),
    "Fwd Packet Length Std": FeatureSemantics(
        "packet_size_variability",
        "danger_candidate",
        "Forward packet-size variability can indicate irregular traffic.",
    ),
    "Bwd Packet Length Max": FeatureSemantics(
        "packet_size",
        "safe_candidate",
        "Large backward responses may indicate established bidirectional communication.",
    ),
    "Bwd Packet Length Min": FeatureSemantics(
        "packet_size",
        "review",
        "Minimum backward packet size is contextual and needs empirical support.",
    ),
    "Bwd Packet Length Mean": FeatureSemantics(
        "packet_size",
        "safe_candidate",
        "Mean backward response size may indicate established bidirectional communication.",
    ),
    "Bwd Packet Length Std": FeatureSemantics(
        "packet_size_variability",
        "review",
        "Backward packet-size variability is contextual and needs empirical support.",
    ),
    "Min Packet Length": FeatureSemantics(
        "packet_size",
        "review",
        "Minimum packet size is contextual and needs empirical support.",
    ),
    "Max Packet Length": FeatureSemantics(
        "packet_size",
        "danger_candidate",
        "Large packet sizes can indicate abnormal payload transfer.",
    ),
    "Packet Length Mean": FeatureSemantics(
        "packet_size",
        "danger_candidate",
        "Mean packet size can indicate payload-heavy traffic.",
    ),
    "Packet Length Std": FeatureSemantics(
        "packet_size_variability",
        "danger_candidate",
        "Packet-size variability can indicate irregular traffic.",
    ),
    "Packet Length Variance": FeatureSemantics(
        "packet_size_variability",
        "danger_candidate",
        "Packet-size variance can indicate irregular traffic.",
    ),
    "Average Packet Size": FeatureSemantics(
        "packet_size",
        "danger_candidate",
        "Average packet size can indicate payload-heavy traffic.",
    ),
    "Avg Fwd Segment Size": FeatureSemantics(
        "packet_size",
        "danger_candidate",
        "Average forward segment size can indicate abnormal source-side payload.",
    ),
    "Avg Bwd Segment Size": FeatureSemantics(
        "packet_size",
        "safe_candidate",
        "Average backward segment size may indicate established bidirectional communication.",
    ),
    "Flow IAT Mean": FeatureSemantics(
        "flow_temporality",
        "safe_candidate",
        "Higher inter-arrival times can indicate less bursty, more regular traffic.",
    ),
    "Flow IAT Std": FeatureSemantics(
        "flow_temporality",
        "danger_candidate",
        "Inter-arrival variability can indicate irregular or bursty traffic.",
    ),
    "Flow IAT Max": FeatureSemantics(
        "flow_temporality",
        "safe_candidate",
        "Longer inter-arrival maxima can indicate less intense traffic.",
    ),
    "Flow IAT Min": FeatureSemantics(
        "flow_temporality",
        "danger_candidate",
        "Very low inter-arrival times can indicate bursty traffic.",
    ),
    "Fwd IAT Total": FeatureSemantics(
        "flow_temporality",
        "safe_candidate",
        "Longer forward inter-arrival totals can indicate less intense traffic.",
    ),
    "Fwd IAT Mean": FeatureSemantics(
        "flow_temporality",
        "safe_candidate",
        "Higher forward inter-arrival means can indicate less bursty traffic.",
    ),
    "Fwd IAT Std": FeatureSemantics(
        "flow_temporality",
        "danger_candidate",
        "Forward inter-arrival variability can indicate irregular traffic.",
    ),
    "Fwd IAT Max": FeatureSemantics(
        "flow_temporality",
        "safe_candidate",
        "Longer forward inter-arrival maxima can indicate less intense traffic.",
    ),
    "Fwd IAT Min": FeatureSemantics(
        "flow_temporality",
        "danger_candidate",
        "Very low forward inter-arrival times can indicate bursty traffic.",
    ),
    "Bwd IAT Total": FeatureSemantics(
        "flow_temporality",
        "safe_candidate",
        "Backward timing evidence can indicate stable response behaviour.",
    ),
    "Bwd IAT Mean": FeatureSemantics(
        "flow_temporality",
        "safe_candidate",
        "Higher backward inter-arrival means can indicate stable response behaviour.",
    ),
    "Bwd IAT Std": FeatureSemantics(
        "flow_temporality",
        "review",
        "Backward inter-arrival variability is contextual and needs empirical support.",
    ),
    "Bwd IAT Max": FeatureSemantics(
        "flow_temporality",
        "safe_candidate",
        "Longer backward inter-arrival maxima can indicate less intense traffic.",
    ),
    "Bwd IAT Min": FeatureSemantics(
        "flow_temporality",
        "review",
        "Minimum backward inter-arrival time is contextual and needs empirical support.",
    ),
    "FIN Flag Count": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "TCP FIN count; a discrete protocol flag that may be suspicious if enriched in attacks.",
    ),
    "SYN Flag Count": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "TCP SYN count; repeated connection initiation can indicate scanning or flooding.",
    ),
    "RST Flag Count": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "TCP RST count; resets can indicate failed or abnormal connection behaviour.",
    ),
    "PSH Flag Count": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "TCP PSH count; a discrete flag that may be suspicious if enriched in attacks.",
    ),
    "ACK Flag Count": FeatureSemantics(
        "tcp_flag",
        "review",
        "TCP ACK is common in normal traffic and needs empirical support before use.",
    ),
    "URG Flag Count": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "TCP URG count; rare flag that may indicate unusual traffic if enriched in attacks.",
    ),
    "CWE Flag Count": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "TCP CWE flag; rare discrete event that may indicate unusual traffic.",
    ),
    "ECE Flag Count": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "TCP ECE flag; discrete protocol flag that may be suspicious if enriched in attacks.",
    ),
    "Fwd PSH Flags": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "Forward PSH flag; discrete protocol event that may be suspicious if enriched in attacks.",
    ),
    "Bwd PSH Flags": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "Backward PSH flag; discrete protocol event that may be suspicious if enriched in attacks.",
    ),
    "Fwd URG Flags": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "Forward URG flag; rare protocol event.",
    ),
    "Bwd URG Flags": FeatureSemantics(
        "tcp_flag",
        "pamp_candidate",
        "Backward URG flag; rare protocol event.",
    ),
    "Fwd Header Length": FeatureSemantics(
        "header_context",
        "review",
        "Header length is transport context and needs empirical support.",
    ),
    "Bwd Header Length": FeatureSemantics(
        "header_context",
        "review",
        "Backward header length is transport context and needs empirical support.",
    ),
    "Fwd Header Length.1": FeatureSemantics(
        "header_context",
        "review",
        "Duplicate forward header-length field; avoid unless empirically necessary.",
    ),
    "Down/Up Ratio": FeatureSemantics(
        "bidirectionality",
        "safe_candidate",
        "Higher response-to-request balance can indicate bidirectional/stable communication.",
    ),
    "Init_Win_bytes_forward": FeatureSemantics(
        "tcp_window",
        "review",
        "Initial TCP window is contextual and needs empirical support.",
    ),
    "Init_Win_bytes_backward": FeatureSemantics(
        "tcp_window",
        "safe_candidate",
        "Backward TCP window may indicate established bidirectional communication.",
    ),
    "act_data_pkt_fwd": FeatureSemantics(
        "flow_volume",
        "danger_candidate",
        "Forward data packet count; high values can indicate source-side activity.",
    ),
    "min_seg_size_forward": FeatureSemantics(
        "packet_size",
        "review",
        "Minimum forward segment size is contextual and needs empirical support.",
    ),
    "Active Mean": FeatureSemantics(
        "active_idle_timing",
        "safe_candidate",
        "Longer active periods can indicate sustained but regular communication.",
    ),
    "Active Std": FeatureSemantics(
        "active_idle_timing",
        "review",
        "Active-period variability is contextual and needs empirical support.",
    ),
    "Active Max": FeatureSemantics(
        "active_idle_timing",
        "safe_candidate",
        "Longer maximum active periods can indicate sustained communication.",
    ),
    "Active Min": FeatureSemantics(
        "active_idle_timing",
        "safe_candidate",
        "Longer minimum active periods can indicate sustained communication.",
    ),
    "Idle Mean": FeatureSemantics(
        "active_idle_timing",
        "safe_candidate",
        "Higher idle times can indicate less bursty traffic.",
    ),
    "Idle Std": FeatureSemantics(
        "active_idle_timing",
        "review",
        "Idle-time variability is contextual and needs empirical support.",
    ),
    "Idle Max": FeatureSemantics(
        "active_idle_timing",
        "safe_candidate",
        "Higher idle maxima can indicate less bursty traffic.",
    ),
    "Idle Min": FeatureSemantics(
        "active_idle_timing",
        "safe_candidate",
        "Higher idle minima can indicate less bursty traffic.",
    ),
}


FEATURE_SEMANTICS: dict[str, FeatureSemantics] = {
    **UNSW_SEMANTICS,
    **CIC_SEMANTICS,
}


def _semantics_for(feature: str) -> FeatureSemantics:
    return FEATURE_SEMANTICS.get(
        feature,
        FeatureSemantics("unclassified", "review", "No manual semantic mapping defined."),
    )


def _strip_columns(df: pd.DataFrame) -> None:
    df.columns = [str(c).strip() for c in df.columns]


def _safe_ratio(num: float, den: float) -> float:
    if den == 0:
        return np.nan
    return float(num / den)


def _numeric_feature_stats(
    df: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base_attack_rate = float(y.mean())
    for col in feature_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        valid = values.notna()
        if valid.sum() == 0:
            continue

        v = values[valid].replace([np.inf, -np.inf], np.nan).dropna()
        yy = y.loc[v.index]
        if v.empty or yy.nunique() < 2:
            continue

        benign = v[yy == 0]
        attack = v[yy == 1]
        if benign.empty or attack.empty:
            continue

        active = v != 0
        active_count = int(active.sum())
        active_attack_count = int(yy[active].sum()) if active_count else 0
        active_attack_rate = _safe_ratio(active_attack_count, active_count)

        auc_raw = np.nan
        try:
            if v.nunique(dropna=True) > 1:
                auc_raw = float(roc_auc_score(yy, v))
        except ValueError:
            auc_raw = np.nan

        mean_b = float(benign.mean())
        mean_a = float(attack.mean())
        med_b = float(benign.median())
        med_a = float(attack.median())
        std_pooled = float(np.sqrt((benign.var(ddof=1) + attack.var(ddof=1)) / 2))
        cohens_d = _safe_ratio(mean_a - mean_b, std_pooled)
        higher_values_point_to = "attack" if auc_raw >= 0.5 else "benign"

        sem = _semantics_for(col)
        rows.append(
            {
                "feature": col,
                "dtype": str(df[col].dtype),
                "conceptual_group": sem.conceptual_group,
                "initial_candidate_signal": sem.candidate_signal,
                "semantic_rationale": sem.rationale,
                "n_valid": int(v.shape[0]),
                "benign_mean": mean_b,
                "attack_mean": mean_a,
                "mean_ratio_attack_over_benign": _safe_ratio(mean_a, mean_b),
                "benign_median": med_b,
                "attack_median": med_a,
                "median_diff_attack_minus_benign": med_a - med_b,
                "cohens_d_attack_minus_benign": cohens_d,
                "auc_raw_higher_means_attack": auc_raw,
                "auc_directional": max(auc_raw, 1.0 - auc_raw)
                if not np.isnan(auc_raw)
                else np.nan,
                "higher_values_point_to": higher_values_point_to,
                "active_count": active_count,
                "active_prevalence": _safe_ratio(active_count, int(v.shape[0])),
                "active_attack_count": active_attack_count,
                "attack_rate_when_active": active_attack_rate,
                "active_attack_lift_vs_base": _safe_ratio(active_attack_rate, base_attack_rate),
            }
        )
    return pd.DataFrame(rows)


def _categorical_stats(
    df: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
    min_count: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    columns = [
        "feature",
        "category",
        "conceptual_group",
        "initial_candidate_signal",
        "count",
        "prevalence",
        "attack_rate",
        "attack_lift_vs_base",
        "suggested_context",
    ]
    base_attack_rate = float(y.mean())
    for col in feature_cols:
        values = df[col].fillna("<missing>").astype(str)
        counts = values.value_counts(dropna=False)
        for category, count in counts.items():
            if int(count) < min_count:
                continue
            mask = values == category
            attack_rate = float(y[mask].mean())
            sem = _semantics_for(col)
            rows.append(
                {
                    "feature": col,
                    "category": category,
                    "conceptual_group": sem.conceptual_group,
                    "initial_candidate_signal": sem.candidate_signal,
                    "count": int(count),
                    "prevalence": float(count / len(df)),
                    "attack_rate": attack_rate,
                    "attack_lift_vs_base": _safe_ratio(attack_rate, base_attack_rate),
                    "suggested_context": _suggest_category_context(attack_rate, base_attack_rate),
                }
            )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["feature", "attack_lift_vs_base", "count"],
        ascending=[True, False, False],
    )


def _suggest_category_context(attack_rate: float, base_attack_rate: float) -> str:
    if attack_rate >= base_attack_rate + 0.20:
        return "danger_context"
    if attack_rate <= base_attack_rate - 0.20:
        return "safe_context"
    return "mixed_context"


def _build_ml_pipeline(
    x_train: pd.DataFrame,
    model: str,
    seed: int,
    rf_n_estimators: int,
) -> Pipeline:
    num_cols = [c for c in x_train.columns if x_train[c].dtype != "object"]
    cat_cols = [c for c in x_train.columns if x_train[c].dtype == "object"]
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )
    pre = ColumnTransformer(transformers=transformers)
    if model == "logistic":
        clf = LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            random_state=seed,
        )
    elif model == "rf":
        clf = RandomForestClassifier(
            n_estimators=rf_n_estimators,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    return Pipeline(steps=[("pre", pre), ("model", clf)])


def _mutual_information(
    x: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:
    cols = list(x.columns)
    encoded = pd.DataFrame(index=x.index)
    discrete_mask = []
    for col in cols:
        if x[col].dtype == "object":
            encoded[col] = pd.factorize(x[col].fillna("<missing>").astype(str))[0]
            discrete_mask.append(True)
        else:
            values = pd.to_numeric(x[col], errors="coerce")
            encoded[col] = values.replace([np.inf, -np.inf], np.nan).fillna(values.median())
            unique = encoded[col].nunique(dropna=True)
            discrete_mask.append(unique <= 20)
    mi = mutual_info_classif(
        encoded,
        y,
        discrete_features=discrete_mask,
        random_state=42,
    )
    return pd.DataFrame({"feature": cols, "mutual_info": mi})


def _aggregate_transformed_importance(
    pipeline: Pipeline,
    importances: np.ndarray,
    original_cols: list[str],
    value_col: str,
) -> pd.DataFrame:
    pre = pipeline.named_steps["pre"]
    names = pre.get_feature_names_out()
    rows = []
    for name, value in zip(names, importances):
        source = _source_column(name, original_cols)
        rows.append({"feature": source, value_col: abs(float(value))})
    return (
        pd.DataFrame(rows)
        .groupby("feature", as_index=False)[value_col]
        .sum()
        .sort_values(value_col, ascending=False)
    )


def _source_column(transformed_name: str, original_cols: list[str]) -> str:
    name = transformed_name.split("__", 1)[-1]
    for col in sorted(original_cols, key=len, reverse=True):
        if name == col or name.startswith(f"{col}_"):
            return col
    return name


def _ml_feature_support(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int,
    ml_train_sample_size: int,
    rf_n_estimators: int,
    permutation_repeats: int,
    permutation_sample_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    x_train = x_train.replace([np.inf, -np.inf], np.nan)
    x_val = x_val.replace([np.inf, -np.inf], np.nan)
    original_cols = list(x_train.columns)
    if ml_train_sample_size > 0 and len(x_train) > ml_train_sample_size:
        sample_idx = x_train.sample(ml_train_sample_size, random_state=seed).index
        x_fit = x_train.loc[sample_idx]
        y_fit = y_train.loc[sample_idx]
    else:
        x_fit = x_train
        y_fit = y_train

    logit = _build_ml_pipeline(x_fit, "logistic", seed, rf_n_estimators)
    logit.fit(x_fit, y_fit)
    logit_score = pd.Series(logit.predict_proba(x_val)[:, 1], index=y_val.index)
    logit_pred = (logit_score >= 0.5).astype(int)
    logit_summary = {
        "model": "LogisticRegression",
        "f1": float(f1_score(y_val, logit_pred, zero_division=0)),
        "ap": float(average_precision_score(y_val, logit_score)),
    }
    coef = logit.named_steps["model"].coef_[0]
    logit_importance = _aggregate_transformed_importance(
        logit,
        coef,
        original_cols,
        "logistic_abs_coef_sum",
    )

    rf = _build_ml_pipeline(x_fit, "rf", seed, rf_n_estimators)
    rf.fit(x_fit, y_fit)
    rf_score = pd.Series(rf.predict_proba(x_val)[:, 1], index=y_val.index)
    rf_pred = (rf_score >= 0.5).astype(int)
    rf_summary = {
        "model": "RandomForest",
        "f1": float(f1_score(y_val, rf_pred, zero_division=0)),
        "ap": float(average_precision_score(y_val, rf_score)),
    }
    rf_importance = _aggregate_transformed_importance(
        rf,
        rf.named_steps["model"].feature_importances_,
        original_cols,
        "rf_impurity_importance_sum",
    )

    if len(x_val) > permutation_sample_size:
        x_perm = x_val.sample(permutation_sample_size, random_state=seed)
        y_perm = y_val.loc[x_perm.index]
    else:
        x_perm = x_val
        y_perm = y_val
    perm = permutation_importance(
        rf,
        x_perm,
        y_perm,
        scoring="average_precision",
        n_repeats=permutation_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    perm_importance = pd.DataFrame(
        {
            "feature": original_cols,
            "rf_permutation_ap_drop_mean": perm.importances_mean,
            "rf_permutation_ap_drop_std": perm.importances_std,
        }
    )

    ml = logit_importance.merge(rf_importance, on="feature", how="outer").merge(
        perm_importance,
        on="feature",
        how="outer",
    )
    summary = pd.DataFrame([logit_summary, rf_summary])
    return ml, summary


def _recommend(stats: pd.DataFrame, mi: pd.DataFrame, ml: pd.DataFrame) -> pd.DataFrame:
    df = stats.merge(mi, on="feature", how="left").merge(ml, on="feature", how="left")
    rows = []
    for _, row in df.iterrows():
        recommendation, reason = _recommend_one(row)
        rows.append(
            {
                **row.to_dict(),
                "recommended_signal": recommendation,
                "recommendation_reason": reason,
            }
        )
    return pd.DataFrame(rows).sort_values(
        [
            "recommended_signal",
            "auc_directional",
            "mutual_info",
            "rf_permutation_ap_drop_mean",
        ],
        ascending=[True, False, False, False],
    )


def _recommend_one(row: pd.Series) -> tuple[str, str]:
    initial = str(row.get("initial_candidate_signal", "review"))
    direction = str(row.get("higher_values_point_to", ""))
    auc = float(row.get("auc_directional", np.nan))
    active_lift = float(row.get("active_attack_lift_vs_base", np.nan))
    active_prev = float(row.get("active_prevalence", np.nan))

    if initial == "pamp_candidate":
        if active_prev <= 0.20 and active_lift >= 1.10:
            return "PAMP", "Rare/discrete event and enriched in attacks in calibration data."
        if active_prev <= 0.20 and active_lift < 0.90:
            return "reject_for_PAMP", "Rare/discrete event but not enriched in attacks."
        return "weak_PAMP_candidate", "Discrete event, but empirical enrichment is weak or mixed."

    if initial == "danger_candidate":
        if direction == "attack" and auc >= 0.60:
            return "Danger", "Higher values point to attacks and match intensity/concentration semantics."
        if direction == "benign" and auc >= 0.60:
            return "not_Danger_review_safe", "Empirical direction points to benign traffic."
        return "weak_Danger_candidate", "Semantic fit exists, but univariate evidence is weak."

    if initial == "safe_candidate":
        if direction == "benign" and auc >= 0.55:
            return "Safe", "Higher values point to benign traffic and match stability semantics."
        if direction == "attack" and auc >= 0.60:
            return "not_Safe_review_danger", "Empirical direction points to attack traffic."
        return "weak_Safe_candidate", "Stability interpretation exists, but evidence is mixed."

    return "review", "No direct numeric signal recommendation."


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze candidate attributes for PAMP, Danger and Safe signals "
            "using calibration data only."
        )
    )
    parser.add_argument("--train", default="datasets/UNSW_NB15_training-set.csv")
    parser.add_argument("--label-col", default="auto")
    parser.add_argument("--benign-label", default="auto")
    parser.add_argument("--validation-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--min-category-count", type=int, default=100)
    parser.add_argument("--ml-train-sample-size", type=int, default=50000)
    parser.add_argument("--rf-n-estimators", type=int, default=80)
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--permutation-sample-size", type=int, default=30000)
    parser.add_argument("--out-dir", default="outputs/signal_analysis_unsw")
    args = parser.parse_args()

    train_path = Path(args.train)
    if not train_path.exists():
        raise FileNotFoundError(f"Calibration dataset not found: {train_path}")

    df = pd.read_csv(train_path)
    _strip_columns(df)
    label_col, benign_label = detect_label_config(df, args.label_col, args.benign_label)
    y = build_labels(df, label_col, benign_label)

    feature_cols = [
        c for c in df.columns if c not in DROP_COLUMNS and c != label_col
    ]
    x = df[feature_cols].copy()
    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=args.validation_size,
        stratify=y,
        random_state=args.seed,
    )

    num_cols = [c for c in x_train.columns if x_train[c].dtype != "object"]
    cat_cols = [c for c in x_train.columns if x_train[c].dtype == "object"]

    stats = _numeric_feature_stats(x_train, y_train, num_cols)
    cats = _categorical_stats(x_train, y_train, cat_cols, args.min_category_count)
    mi = _mutual_information(x_train, y_train)
    ml, ml_summary = _ml_feature_support(
        x_train,
        y_train,
        x_val,
        y_val,
        seed=args.seed,
        ml_train_sample_size=args.ml_train_sample_size,
        rf_n_estimators=args.rf_n_estimators,
        permutation_repeats=args.permutation_repeats,
        permutation_sample_size=args.permutation_sample_size,
    )
    recommendations = _recommend(stats, mi, ml)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_dir / "numeric_stats.csv", index=False)
    cats.to_csv(out_dir / "categorical_context.csv", index=False)
    mi.to_csv(out_dir / "mutual_information.csv", index=False)
    ml.to_csv(out_dir / "ml_feature_support.csv", index=False)
    ml_summary.to_csv(out_dir / "ml_validation_summary.csv", index=False)
    recommendations.to_csv(out_dir / "signal_recommendations.csv", index=False)

    print(f"Rows used for signal analysis: {len(x_train)}")
    print(f"Internal validation rows for ML support: {len(x_val)}")
    print(f"Base attack rate in signal analysis split: {float(y_train.mean()):.4f}")
    print("\nModel support on internal validation:")
    print(ml_summary.to_string(index=False))
    print("\nTop recommendations:")
    cols = [
        "feature",
        "initial_candidate_signal",
        "recommended_signal",
        "higher_values_point_to",
        "auc_directional",
        "mutual_info",
        "rf_permutation_ap_drop_mean",
        "recommendation_reason",
    ]
    print(recommendations[cols].head(20).to_string(index=False))
    print(f"\nSaved outputs in: {out_dir}")


if __name__ == "__main__":
    main()
