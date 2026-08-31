from __future__ import annotations

import math
from typing import Any, Mapping


UNSW_SIGNAL_FEATURES = (
    "dur",
    "rate",
    "sload",
    "dload",
    "spkts",
    "dpkts",
    "ct_dst_src_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_srv_dst",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_ltm",
)

CIC_SIGNAL_FEATURES = (
    "Flow Packets/s",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Total Length of Fwd Packets",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Max",
    "Average Packet Size",
    "Packet Length Mean",
    "PSH Flag Count",
)

CIC_AUXILIARY_ANALYSIS_FEATURES = (
    "Flow Duration",
    "Flow Bytes/s",
    "Total Length of Bwd Packets",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Max Packet Length",
    "Packet Length Std",
    "Packet Length Variance",
    "Avg Fwd Segment Size",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Max",
)

DEFAULT_SIGNAL_FEATURES = UNSW_SIGNAL_FEATURES + CIC_SIGNAL_FEATURES


def normalize(x: float, min_v: float, max_v: float) -> float:
    if max_v == min_v:
        return 0.0
    return (x - min_v) / (max_v - min_v)


def extract_signals_row(
    row: Mapping[str, Any],
    stats: Mapping[str, float],
) -> dict[str, float]:
    """
    Extrai os sinais finais PAMP, Danger e Safe.

    A selecao entre UNSW-NB15 e CIC-IDS2017 e feita pelas colunas presentes
    no fluxo. A formulacao antiga foi removida para evitar ambiguidade nos
    comandos e na reproducao dos resultados finais.
    """

    if _has_any(row, ("Flow Duration", "Flow Packets/s", "Flow Bytes/s")):
        return _extract_signals_cic(row, stats)

    return _extract_signals_unsw(row, stats)


def _extract_signals_unsw(
    row: Mapping[str, Any],
    stats: Mapping[str, float],
) -> dict[str, float]:
    # PAMP: hipotese exploratoria com candidatos discretos de baixo peso.
    http_evidence = _flag_on(_get_value(row, "ct_flw_http_mthd", 0))
    ftp_evidence = _mean(
        [
            _flag_on(_get_value(row, "is_ftp_login", 0)),
            _flag_on(_get_value(row, "ct_ftp_cmd", 0)),
        ]
    )
    # The FTP fields are one evidence family, not two independent confirmations.
    # This expression is mathematically equivalent to the previous 0.2 + 0.2 sum.
    pamp = _clamp_01(0.4 * http_evidence + 0.4 * ftp_evidence)

    # Danger: intensidade e concentracao sustentadas pela analise do treino.
    rate_n = _norm_feature(row, stats, "rate")
    sload_n = _norm_feature(row, stats, "sload")
    ct_state_ttl_n = _norm_feature(row, stats, "ct_state_ttl")
    ct_dst_sport_ltm_n = _norm_feature(row, stats, "ct_dst_sport_ltm")
    ct_src_dport_ltm_n = _norm_feature(row, stats, "ct_src_dport_ltm")
    ct_dst_src_ltm_n = _norm_feature(row, stats, "ct_dst_src_ltm")
    ct_srv_dst_n = _norm_feature(row, stats, "ct_srv_dst")
    ct_srv_src_n = _norm_feature(row, stats, "ct_srv_src")
    ct_dst_ltm_n = _norm_feature(row, stats, "ct_dst_ltm")
    ct_src_ltm_n = _norm_feature(row, stats, "ct_src_ltm")
    danger = _weighted_mean(
        [
            (rate_n, 1.0),
            (sload_n, 1.0),
            (ct_state_ttl_n, 1.0),
            (ct_dst_sport_ltm_n, 1.0),
            (ct_src_dport_ltm_n, 1.0),
            (ct_dst_src_ltm_n, 1.0),
            (ct_srv_dst_n, 0.5),
            (ct_srv_src_n, 0.5),
            (ct_dst_ltm_n, 0.5),
            (ct_src_ltm_n, 0.5),
        ]
    )

    # Safe: volume bidirecional e estados associados a benignidade na calibracao.
    dur_n = _norm_feature(row, stats, "dur")
    dload_n = _norm_feature(row, stats, "dload")
    spkts_n = _norm_feature(row, stats, "spkts")
    dpkts_n = _norm_feature(row, stats, "dpkts")
    state = str(_get_value(row, "state", "")).upper()
    state_safe = 1.0 if state == "CON" else 0.5 if state == "FIN" else 0.0
    safe = _weighted_mean(
        [
            (dload_n, 1.0),
            (dpkts_n, 1.0),
            (spkts_n, 0.8),
            (dur_n, 0.7),
            (_invert(rate_n), 0.5),
            (state_safe, 1.0),
        ]
    )

    return {
        "pamp": float(pamp),
        "danger": float(danger),
        "safe": float(safe),
    }


def _extract_signals_cic(
    row: Mapping[str, Any],
    stats: Mapping[str, float],
) -> dict[str, float]:
    # PAMP: PSH foi a flag TCP discreta mantida pela analise empirica.
    pamp = _flag_on(_get_value(row, "PSH Flag Count", 0))

    # Danger: trafego intenso e pouco volume forward.
    flow_packets_s = _norm_log_feature(row, stats, "Flow Packets/s")
    fwd_packets_s = _norm_log_feature(row, stats, "Fwd Packets/s")
    bwd_packets_s = _norm_log_feature(row, stats, "Bwd Packets/s")
    fwd_pkt_len_mean = _norm_log_feature(row, stats, "Fwd Packet Length Mean")
    total_fwd_len = _norm_log_feature(row, stats, "Total Length of Fwd Packets")
    danger = _mean(
        [
            flow_packets_s,
            fwd_packets_s,
            bwd_packets_s,
            _invert(fwd_pkt_len_mean),
            _invert(total_fwd_len),
        ]
    )

    # Safe: volumes e tamanhos de pacote associados a benignidade na calibracao.
    fwd_pkt_len_max = _norm_log_feature(row, stats, "Fwd Packet Length Max")
    avg_pkt_size = _norm_log_feature(row, stats, "Average Packet Size")
    pkt_len_mean = _norm_log_feature(row, stats, "Packet Length Mean")
    safe = _mean(
        [
            fwd_pkt_len_mean,
            fwd_pkt_len_max,
            total_fwd_len,
            avg_pkt_size,
            pkt_len_mean,
        ]
    )

    return {
        "pamp": float(pamp),
        "danger": float(danger),
        "safe": float(safe),
    }


def _norm_feature(
    row: Mapping[str, Any],
    stats: Mapping[str, float],
    feature: str,
) -> float | None:
    value = _to_float(_get_value(row, feature, None))
    if value is None:
        return None
    min_v = stats.get(f"{feature}_min")
    max_v = stats.get(f"{feature}_max")
    if min_v is None or max_v is None or max_v == min_v:
        return None
    return _clamp_01(normalize(value, float(min_v), float(max_v)))


def _norm_log_feature(
    row: Mapping[str, Any],
    stats: Mapping[str, float],
    feature: str,
) -> float | None:
    value = _to_float(_get_value(row, feature, None))
    if value is None:
        return None
    min_v = stats.get(f"{feature}_min")
    max_v = stats.get(f"{feature}_max")
    if min_v is None or max_v is None or max_v == min_v:
        return None

    value_log = math.log1p(max(0.0, value))
    min_log = math.log1p(max(0.0, float(min_v)))
    max_log = math.log1p(max(0.0, float(max_v)))
    if max_log == min_log:
        return None
    return _clamp_01(normalize(value_log, min_log, max_log))


def _mean(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None]
    if not vals:
        return 0.0
    return _clamp_01(sum(vals) / len(vals))


def _weighted_mean(values: list[tuple[float | None, float]]) -> float:
    numerator = 0.0
    denominator = 0.0
    for value, weight in values:
        if value is None or weight <= 0:
            continue
        numerator += value * weight
        denominator += weight
    if denominator == 0.0:
        return 0.0
    return _clamp_01(numerator / denominator)


def _invert(value: float | None) -> float | None:
    if value is None:
        return None
    return 1.0 - value


def _get_value(row: Mapping[str, Any], key: str, default: Any) -> Any:
    if hasattr(row, "get"):
        return row.get(key, default)
    return getattr(row, key, default)


def _to_float(value: Any, default: float | None = 0.0) -> float | None:
    try:
        if value is None:
            return default
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return default
        value_f = float(value)
        if math.isnan(value_f) or math.isinf(value_f):
            return default
        return value_f
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return default
        value_i = int(float(value))
        return value_i
    except (TypeError, ValueError):
        return default


def _has_any(row: Mapping[str, Any], names: tuple[str, ...]) -> bool:
    for name in names:
        if hasattr(row, "__contains__") and name in row:
            return True
        if hasattr(row, "get") and row.get(name) is not None:
            return True
    return False


def _flag_on(value: Any) -> float:
    return 1.0 if _to_int(value, 0) > 0 else 0.0


def _clamp_01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value
