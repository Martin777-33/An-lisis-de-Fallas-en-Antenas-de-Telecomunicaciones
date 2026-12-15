import streamlit as st
import pandas as pd
import numpy as np
import os
import time
import re

st.set_page_config(page_title="Diagnóstico Antenas 5G", layout="wide")
st.title("📡 Panel de Diagnóstico en Tiempo Real")

# ✅ Debe coincidir con el script de inferencia
log_path = "diagnostico_log_v2.csv"
REFRESH_SEC = 1.0

# Si el último diagnóstico tiene más de X segundos, lo consideramos "viejo" y ponemos N/A
DIAG_STALE_SEC = 15

# =========================
# Helpers
# =========================
def safe_read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, on_bad_lines="skip")
    except Exception:
        return pd.DataFrame()

def to_numeric_safe(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def last_non_live(df: pd.DataFrame):
    if "prediccion" not in df.columns:
        return None
    d2 = df[df["prediccion"].astype(str).str.upper() != "LIVE"]
    if len(d2) == 0:
        return None
    return d2.iloc[-1]

def fmt_ghz(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    return f"{x/1e9:.3f} GHz"

def fmt_mhz(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    return f"{x:+.1f} MHz"

def state_badge(label, ok: bool, detail=""):
    if ok:
        st.success(f"{label} ✅ {detail}".strip())
    else:
        st.error(f"{label} ❌ {detail}".strip())

def state_warn(label, detail=""):
    st.warning(f"{label} ⚠️ {detail}".strip())

def state_neutral(label, detail=""):
    st.info(f"{label} ℹ️ {detail}".strip())

def is_no_signal_pred(pred: str) -> bool:
    p = str(pred).strip().lower()
    return ("estado0:nosignal" in p) or ("nosignal" in p) or ("no signal" in p)

def is_leakage_pred(pred: str) -> bool:
    p = str(pred).strip().lower()
    return ("estado0b" in p) or ("leakage" in p) or ("noantenna" in p)

def is_out_of_band_pred(pred: str) -> bool:
    p = str(pred).strip().lower()
    return ("fuera de la banda" in p) or ("outofband" in p) or ("out of band" in p)

def extract_ml_label(pred: str):
    if not isinstance(pred, str):
        return ("", False)

    p = pred.strip()
    if p == "":
        return ("", False)

    head = p.split("|")[0].strip()
    head_u = head.upper()

    banned = [
        "LIVE", "INBAND_OK", "INBAND_SHIFTED", "SHIFTED", "NOTSHIFTED",
        "NOSIGNAL", "OUTOFBAND", "ANTENA FUERA", "(SIN MODELO)", "SIN MODELO",
        "ESTADO0", "ESTADO1", "ESTADO2", "ESTADO3", "LEAKAGE"
    ]

    if any(b in head_u for b in banned):
        return ("", False)

    if is_out_of_band_pred(p) or is_no_signal_pred(p) or is_leakage_pred(p):
        return ("", False)

    if re.search(r"\b(MHZ|GHZ|DB|DBM)\b", head_u):
        return ("", False)

    if len(head) > 40:
        return ("", False)

    return (head, True)

def is_diag_stale(latest_ts, diag_ts) -> bool:
    """Si el diagnóstico es muy viejo vs la última telemetría, evitamos semáforos engañosos."""
    try:
        if pd.isna(latest_ts) or pd.isna(diag_ts):
            return True
        dt = (latest_ts - diag_ts).total_seconds()
        return dt > DIAG_STALE_SEC
    except Exception:
        return True

# =========================
# UI refresh loop
# =========================
placeholder = st.empty()

while True:
    with placeholder.container():
        if not os.path.exists(log_path):
            st.warning(f"Esperando archivo '{log_path}'…")
            st.stop()

        df = safe_read_csv(log_path)
        if df.empty:
            st.info("El log existe pero aún no tiene datos válidos.")
            time.sleep(REFRESH_SEC)
            continue

        # timestamp
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        numeric_cols = [
            "center_freq", "f_res_Hz", "df_ref_MHz", "freq_peak_Hz",
            "P_mean_dB", "P_peak_dB", "deltaP_dB",
            "P_std_dB", "BW_Hz", "centroid_Hz",
            "minS11_dB", "nvec_accum"
        ]
        df = to_numeric_safe(df, numeric_cols)

        latest = df.iloc[-1]
        last_diag = last_non_live(df)

        # =========================
        # Telemetría
        # =========================
        st.subheader("🛰️ Telemetría (tiempo real)")

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            ts = latest.get("timestamp", None)
            st.metric("⏱️ Última lectura", ts.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(ts) else "N/A")
        with c2:
            st.metric("🔍 Modo", str(latest.get("modo", "N/A")))
        with c3:
            st.metric("🤖 Modelo", str(latest.get("modelo_id", "N/A")))
        with c4:
            pm = latest.get("P_mean_dB", np.nan)
            st.metric("⚡ P_mean (dB)", f"{pm:.2f}" if pd.notna(pm) else "N/A")
        with c5:
            ppk = latest.get("P_peak_dB", np.nan)
            st.metric("🚀 P_peak (dB)", f"{ppk:.2f}" if pd.notna(ppk) else "N/A")
        with c6:
            dp = latest.get("deltaP_dB", np.nan)
            st.metric("📶 ΔP = Ppk - Pm (dB)", f"{dp:.1f}" if pd.notna(dp) else "N/A")

        c7, c8, c9, c10 = st.columns(4)
        with c7:
            fc = latest.get("center_freq", np.nan)
            st.metric("🎛️ fc (USRP)", fmt_ghz(fc))
        with c8:
            fpk = latest.get("freq_peak_Hz", np.nan)
            st.metric("📍 f_peak (FFT)", fmt_ghz(fpk))
        with c9:
            bw = latest.get("BW_Hz", np.nan)
            st.metric("📏 BW (Hz)", f"{bw:.0f}" if pd.notna(bw) else "N/A")
        with c10:
            s11 = latest.get("minS11_dB", np.nan)
            st.metric("📉 S11", f"{s11:.2f} dB" if pd.notna(s11) else "N/A (wireless)")

        st.divider()

        # =========================
        # Diagnóstico (último sweep)
        # =========================
        st.subheader("🧠 Diagnóstico (último sweep)")

        if last_diag is None:
            st.info("Aún no hay una fila de diagnóstico (no-LIVE).")
        else:
            pred = str(last_diag.get("prediccion", "N/A"))
            f_res = last_diag.get("f_res_Hz", np.nan)
            df_mhz = last_diag.get("df_ref_MHz", np.nan)

            dp_d = last_diag.get("deltaP_dB", np.nan)
            ppk_d = last_diag.get("P_peak_dB", np.nan)

            # Freshness: si diagnóstico es viejo, mostrar N/A
            diag_ts = last_diag.get("timestamp", None)
            latest_ts = latest.get("timestamp", None)
            stale = is_diag_stale(latest_ts, diag_ts)

            # Pred flags
            nosignal = is_no_signal_pred(pred)
            leakage = is_leakage_pred(pred)
            outband = is_out_of_band_pred(pred)

            # Estado 0: primero manda pred, luego fallback a umbrales
            if stale:
                signal_state = "N/A"
                signal_ok = None
            elif nosignal:
                signal_state = "NoSignal"
                signal_ok = False
            elif leakage:
                signal_state = "Leakage/NoAntenna"
                signal_ok = False
            else:
                # fallback umbrales (solo si no hay etiqueta)
                signal_ok = (pd.notna(dp_d) and dp_d >= 10.0) and (pd.notna(ppk_d) and ppk_d > -80.0)
                signal_state = "SignalDetected" if signal_ok else "NoSignal"

            # Estado 1: banda (N/A si no hay señal o stale)
            if stale or (signal_ok is False) or leakage:
                inband = None
            elif outband:
                inband = False
            else:
                inband = pd.notna(f_res) and (3.3e9 <= f_res <= 3.8e9)

            # Estado 2: shift (solo si inband True y df existe)
            if (inband is not True) or (not pd.notna(df_mhz)):
                shifted = None
            else:
                shifted = abs(df_mhz) > 20.0

            ml_label, is_ml = extract_ml_label(pred)

            s0, s1, s2, s3 = st.columns(4)

            with s0:
                if stale:
                    state_neutral("Estado 0: Señal", "N/A (diagnóstico viejo)")
                elif leakage:
                    state_warn("Estado 0: Señal", "Leakage/NoAntenna")
                else:
                    state_badge("Estado 0: Señal", bool(signal_ok), signal_state)

            with s1:
                if inband is None:
                    state_neutral("Estado 1: Banda", "N/A")
                else:
                    state_badge("Estado 1: Banda", bool(inband), "InBand (n78)" if inband else "OutOfBand")

            with s2:
                if shifted is None:
                    state_neutral("Estado 2: Shift", "N/A (sin banda o sin Δf)")
                else:
                    state_neutral("Estado 2: Shift", "Shifted" if shifted else "NotShifted")

            with s3:
                if is_ml:
                    st.info(f"Estado 3: ML ✅ → {ml_label}")
                else:
                    st.warning("Estado 3: ML → (aún no aplicado / pred no es etiqueta ML)")

            d1, d2, d3, d4, d5 = st.columns(5)
            with d1:
                st.metric("📡 f_res", fmt_ghz(f_res))
            with d2:
                st.metric("📐 Δf vs referencia", fmt_mhz(df_mhz))
            with d3:
                st.metric("🧾 Predicción", pred)
            with d4:
                nacc = last_diag.get("nvec_accum", np.nan)
                st.metric("📦 nvec_accum", f"{int(nacc)}" if pd.notna(nacc) else "N/A")
            with d5:
                st.metric("🏷️ Clase ML", ml_label if is_ml else "N/A")

        st.divider()

        # =========================
        # Gráficas
        # =========================
        colA, colB = st.columns([2, 1])

        with colA:
            st.subheader("📈 Telemetría (LIVE): potencia y ΔP")
            df_live = df[df["prediccion"].astype(str).str.upper() == "LIVE"].copy()

            if len(df_live) >= 5 and "timestamp" in df_live.columns:
                df_live = df_live.dropna(subset=["timestamp"]).set_index("timestamp")
                chart_cols = [c for c in ["P_mean_dB", "P_peak_dB", "deltaP_dB"] if c in df_live.columns]
                if chart_cols:
                    st.line_chart(df_live[chart_cols].tail(300))
                else:
                    st.info("No hay columnas de potencia para graficar.")
            else:
                st.info("Aún no hay suficientes puntos LIVE para graficar.")

            st.subheader("📉 Diagnóstico por sweep: Δf (MHz)")
            df_diag = df[df["prediccion"].astype(str).str.upper() != "LIVE"].copy()
            if len(df_diag) >= 2 and "timestamp" in df_diag.columns:
                df_diag = df_diag.dropna(subset=["timestamp"]).set_index("timestamp")
                if "df_ref_MHz" in df_diag.columns:
                    st.line_chart(df_diag[["df_ref_MHz"]].tail(200))
                else:
                    st.info("No existe df_ref_MHz en el log.")
            else:
                st.info("Aún no hay suficientes diagnósticos (no-LIVE).")

        with colB:
            st.subheader("📋 Últimos 30 registros (raw)")
            st.dataframe(df.tail(30), width="stretch")

            st.subheader("🧾 Últimos 10 diagnósticos (sin LIVE)")
            df_diag2 = df[df["prediccion"].astype(str).str.upper() != "LIVE"].tail(10)
            if len(df_diag2) == 0:
                st.info("Sin diagnósticos todavía.")
            else:
                cols_show = [c for c in ["timestamp","prediccion","f_res_Hz","df_ref_MHz","P_mean_dB","P_peak_dB","deltaP_dB","nvec_accum"] if c in df_diag2.columns]
                st.dataframe(df_diag2[cols_show], width="stretch")

    time.sleep(REFRESH_SEC)

