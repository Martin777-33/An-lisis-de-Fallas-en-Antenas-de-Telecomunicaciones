import os
import csv
import time
import json
from datetime import datetime
from collections import deque, Counter

import zmq
import joblib
import pandas as pd

# =========================
# CONFIG
# =========================
ZMQ_PORT = 6000
ZMQ_ADDR = f"tcp://localhost:{ZMQ_PORT}"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = r"C:\Users\marto\OneDrive\Escritorio\tesis antenas simuladas\tesisentrenamiento\inferencia"
LOG_PATH = os.path.join(BASE_DIR, "diagnostico_log_v2.csv")

LIVE_LOG_EVERY_SEC = 1.0
SWEEP_TIMEOUT_SEC = 12.0
MAX_SWEEP_POINTS = 3000

# Reglas RF
N78_MIN_HZ = 3.3e9
N78_MAX_HZ = 3.8e9

F_START = 3.30e9
F_STEP  = 5e6
RESET_TOL = 2 * F_STEP

F_REF = 3.55e9
DF_TH = 20e6

USE_BASELINE = False
baseline_f_res_corr = None

# Estado0 fallback (si no llega signal_state)
P_MEAN_PRESENT_TH = -30.0
P_MEAN_NOISE_TH   = -36.0
DELTA_P_TH        = 8.0
LEAK_DELTA_P_TH   = 10.0
P_PEAK_MIN = -80.0

# ✅ Gate: ahora BW_Hz = OBW (del extractor nuevo)
OBW_MIN_HZ = 12000.0  # debe igualar (o ser un poco menor) al extractor

# Votación Estado3
VOTE_K = 7
VOTE_MIN_COUNT = 4
ml_hist = deque(maxlen=VOTE_K)

def vote_label(new_label: str):
    if not new_label:
        return None
    ml_hist.append(str(new_label))
    c = Counter(ml_hist)
    lab, cnt = c.most_common(1)[0]
    return lab if cnt >= VOTE_MIN_COUNT else None

# Modelo
MODEL_PKL_PATH = os.path.join(SCRIPT_DIR, "rf_antenas.pkl")
MODEL_META_PATH = os.path.join(SCRIPT_DIR, "rf_antenas_metadata.json")
FORCE_DISABLE_ML = False

# ZMQ
ctx = zmq.Context()
socket = ctx.socket(zmq.SUB)
socket.connect(ZMQ_ADDR)
socket.setsockopt_string(zmq.SUBSCRIBE, "")
socket.setsockopt(zmq.RCVTIMEO, 2000)

# CSV
HEADER = [
    "timestamp", "modo", "modelo_id", "prediccion",
    "center_freq",
    "f_res_Hz",
    "f_res_corr_Hz",
    "df_ref_MHz",
    "freq_offset_hz",
    "freq_peak_Hz",
    "P_mean_dB", "P_peak_dB", "deltaP_dB",
    "P_std_dB", "BW_Hz", "centroid_Hz",
    "minS11_dB",
    "nvec_accum",
    "ml_label"
]

def blank_row(ts, pred):
    row = [""] * len(HEADER)
    row[0] = ts
    row[1] = "inalambrico"
    row[2] = "inalambrico_M1"
    row[3] = pred
    return row

def safe_float(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except:
        return None

def safe_int(x):
    try:
        if x is None or x == "":
            return None
        return int(float(x))
    except:
        return None

def safe_str(x):
    try:
        if x is None:
            return ""
        return str(x)
    except:
        return ""

def ensure_log():
    os.makedirs(BASE_DIR, exist_ok=True)
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(HEADER)

def append_row(row):
    if len(row) != len(HEADER):
        print(f"⚠️ append_row: columnas={len(row)} pero HEADER={len(HEADER)} (omitido)")
        return
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())

def sweep_reset(fc, last_fc):
    return (last_fc is not None) and (fc < last_fc - RESET_TOL) and (abs(fc - F_START) < 3 * F_STEP)

def compute_best_point(points):
    if not points:
        return None, None
    best = max(points, key=lambda x: x["P_peak"])
    return best["fc"], best

def estado0_desde_signal_state(signal_state, Pm=None, dP=None, extra=None):
    ss = safe_str(signal_state).strip().lower()
    if ss == "nosignal":
        return ("Estado0:NoSignal", "signal_state=NoSignal")
    if ("leakage" in ss) or ("spur" in ss):
        return ("Estado0b:Leakage/NoAntenna", f"signal_state={signal_state}")
    if ss == "signaldetected":
        det = "signal_state=SignalDetected"
        if (Pm is not None) and (dP is not None):
            det += f" | Pm={Pm:.1f}dB ΔP={dP:.1f}dB"
        if extra:
            det += f" | {extra}"
        return ("Estado0:SignalDetected", det)
    return (None, None)

def estado0_fallback_por_potencia(Pm, Ppk, dP):
    if Pm is None or dP is None or Ppk is None:
        return ("Estado0:NoSignal", "faltan campos")
    if Pm >= P_MEAN_PRESENT_TH:
        return ("Estado0:SignalDetected", f"P_mean={Pm:.1f} dB")
    if Pm <= P_MEAN_NOISE_TH:
        if dP >= LEAK_DELTA_P_TH:
            return ("Estado0b:Leakage/NoAntenna", f"P_mean={Pm:.1f} dB, ΔP={dP:.1f} dB")
        if dP < DELTA_P_TH:
            return ("Estado0:NoSignal", f"P_mean={Pm:.1f} dB, ΔP={dP:.1f} dB")
        return ("Estado0:Weak", f"P_mean={Pm:.1f} dB, ΔP={dP:.1f} dB")
    if dP >= LEAK_DELTA_P_TH:
        return ("Estado0b:Leakage/NoAntenna", f"P_mean={Pm:.1f} dB, ΔP={dP:.1f} dB")
    if dP < DELTA_P_TH:
        return ("Estado0:NoSignal", f"P_mean={Pm:.1f} dB, ΔP={dP:.1f} dB")
    return ("Estado0:Weak", f"P_mean={Pm:.1f} dB, ΔP={dP:.1f} dB")

# ===== ML =====
USE_ML = False
ml_model = None
ml_features = None

def load_ml():
    global USE_ML, ml_model, ml_features
    if FORCE_DISABLE_ML:
        print("⚠️ ML desactivado por FORCE_DISABLE_ML.")
        return
    if not (os.path.exists(MODEL_PKL_PATH) and os.path.exists(MODEL_META_PATH)):
        print(f"⚠️ No encuentro modelo/meta: {MODEL_PKL_PATH} | {MODEL_META_PATH}")
        return
    try:
        ml_model = joblib.load(MODEL_PKL_PATH)
        meta = json.load(open(MODEL_META_PATH, "r", encoding="utf-8"))
        feats = meta.get("features", None)
        if not feats or not isinstance(feats, list):
            print("⚠️ metadata.json sin 'features'. ML off.")
            return
        ml_features = feats
        USE_ML = True
        print(f"✅ ML activo: {os.path.basename(MODEL_PKL_PATH)}")
        print(f"✅ Features: {ml_features}")
    except Exception as e:
        print("⚠️ Error ML:", e)

def infer_ml_from_features(feature_dict):
    if (not USE_ML) or (ml_model is None) or (ml_features is None):
        return None
    try:
        row = {k: feature_dict.get(k, None) for k in ml_features}
        df = pd.DataFrame([row])
        for c in ml_features:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if df.isna().any(axis=1).iloc[0]:
            return None
        pred = ml_model.predict(df[ml_features])[0]
        return str(pred)
    except Exception as e:
        print("⚠️ ML infer error:", e)
        return None

# ===== startup =====
ensure_log()
load_ml()

print("🧠 Inferencia iniciada")
print(f"📂 Log: {LOG_PATH}")
print(f"📡 OBW_MIN_HZ={OBW_MIN_HZ} | USE_ML={USE_ML}")

# ===== sweep state =====
sweep_points = []
last_fc = None
last_live = 0.0
last_activity = time.time()

offset_ema = None
OFFSET_ALPHA = 0.15

while True:
    try:
        msg = socket.recv_string()
        data = json.loads(msg)
        now = time.time()

        fc   = safe_float(data.get("center_freq"))
        fpk  = safe_float(data.get("freq_peak_Hz"))
        Ppk  = safe_float(data.get("P_peak_dB"))
        Pm   = safe_float(data.get("P_mean_dB"))
        dP   = safe_float(data.get("deltaP_dB"))
        nacc = safe_int(data.get("nvec_accum"))

        BW_Hz = safe_float(data.get("BW_Hz"))  # ✅ OBW del extractor
        Pstd  = safe_float(data.get("P_std_dB"))
        centroid = safe_float(data.get("centroid_Hz"))

        signal_state = data.get("signal_state", None)
        snr_peak_dB = safe_float(data.get("snr_peak_dB"))
        center_boost_dB = safe_float(data.get("center_boost_dB"))
        peak_is_edge = data.get("peak_is_edge", None)
        tone_score = safe_float(data.get("tone_score_dB"))

        # CFO offset estimado si no viene
        freq_offset_hz = safe_float(data.get("freq_offset_hz"))
        if freq_offset_hz is None and (fc is not None) and (fpk is not None):
            inst_off = (fpk - fc)
            offset_ema = inst_off if offset_ema is None else (1 - OFFSET_ALPHA) * offset_ema + OFFSET_ALPHA * inst_off
            freq_offset_hz = offset_ema

        if None in (fc, Ppk, Pm, dP):
            continue

        # LIVE
        if (now - last_live) >= LIVE_LOG_EVERY_SEC:
            last_live = now
            append_row([
                datetime.now().isoformat(timespec="seconds"),
                "inalambrico", "inalambrico_M1", "LIVE",
                fc, "", "", "",
                freq_offset_hz if freq_offset_hz is not None else "",
                fpk if fpk is not None else "",
                Pm, Ppk, dP,
                Pstd if Pstd is not None else "",
                BW_Hz if BW_Hz is not None else "",
                centroid if centroid is not None else "",
                "",
                nacc if nacc is not None else "",
                ""
            ])

        # Estado0
        extra = []
        if snr_peak_dB is not None: extra.append(f"snr={snr_peak_dB:.1f}dB")
        if center_boost_dB is not None: extra.append(f"cboost={center_boost_dB:.1f}dB")
        if tone_score is not None: extra.append(f"tone={tone_score:.1f}dB")
        if BW_Hz is not None: extra.append(f"obw={BW_Hz/1e3:.1f}kHz")
        if peak_is_edge is not None: extra.append(f"edge={int(bool(peak_is_edge))}")
        extra_txt = " ".join(extra) if extra else None

        e0_label, e0_det = estado0_desde_signal_state(signal_state, Pm=Pm, dP=dP, extra=extra_txt)
        if e0_label is None:
            e0_label, e0_det = estado0_fallback_por_potencia(Pm, Ppk, dP)

        # ✅ Gate adicional: OBW suficiente
        obw_ok = (BW_Hz is not None) and (BW_Hz >= OBW_MIN_HZ)

        # acumular sweep solo si señal válida
        if (e0_label == "Estado0:SignalDetected") and obw_ok and (Ppk > P_PEAK_MIN):
            sweep_points.append({
                "fc": fc,
                "P_peak": Ppk,
                "raw": data,
                "freq_offset_hz": freq_offset_hz
            })

        if len(sweep_points) > MAX_SWEEP_POINTS:
            sweep_points = sweep_points[-MAX_SWEEP_POINTS:]

        end_sweep = sweep_reset(fc, last_fc) or ((now - last_activity) > SWEEP_TIMEOUT_SEC)
        last_fc = fc
        last_activity = now
        if not end_sweep:
            continue

        f_res, best = compute_best_point(sweep_points)
        sweep_points = []
        ts = datetime.now().isoformat(timespec="seconds")

        if f_res is None or best is None:
            pred = "Estado0:NoSignal | no hubo puntos SignalDetected (OBW gate) en sweep"
            append_row(blank_row(ts, pred))
            print(f"🟥 {pred}")
            continue

        raw = best["raw"]
        off = best.get("freq_offset_hz", None)
        f_res_corr = f_res - off if off is not None else f_res

        Pm_best = safe_float(raw.get("P_mean_dB"))
        Ppk_best = safe_float(raw.get("P_peak_dB"))
        dP_best = safe_float(raw.get("deltaP_dB"))
        nacc_best = safe_int(raw.get("nvec_accum"))

        # Estado1
        inband = (N78_MIN_HZ <= f_res_corr <= N78_MAX_HZ)
        estado1_txt = "InBand(n78)" if inband else "OutOfBand"

        # Estado2
        if USE_BASELINE:
            if baseline_f_res_corr is None:
                baseline_f_res_corr = f_res_corr
            df_ref_mhz = (f_res_corr - baseline_f_res_corr) / 1e6
            ref_txt = "baseline"
        else:
            df_ref_mhz = (f_res_corr - F_REF) / 1e6
            ref_txt = "F_REF"
        shifted = abs(df_ref_mhz) > (DF_TH / 1e6)
        estado2 = "Shifted" if shifted else "NotShifted"

        # ML + votación
        ml_raw = None
        ml_label = None
        if USE_ML:
            feature_dict = {
                "f_res_corr_Hz": f_res_corr,
                "df_ref_MHz": df_ref_mhz,
                "P_mean_dB": Pm_best,
                "P_peak_dB": Ppk_best,
                "deltaP_dB": dP_best,
                "nvec_accum": nacc_best
            }
            ml_raw = infer_ml_from_features(feature_dict)
            ml_voted = vote_label(ml_raw)
            ml_label = ml_voted if ml_voted else ml_raw

        if USE_ML and ml_label:
            pred = (
                f"Estado3:ML={ml_label}"
                + (f" (raw={ml_raw})" if (ml_raw and ml_raw != ml_label) else "")
                + f" | Estado1:{estado1_txt} | Estado2:{estado2} ({df_ref_mhz:+.1f}MHz vs {ref_txt})"
                + f" | f_res={f_res_corr/1e9:.3f}GHz"
            )
        else:
            pred = (
                f"Estado1:{estado1_txt} | Estado2:{estado2} ({df_ref_mhz:+.1f}MHz vs {ref_txt})"
                f" | f_res={f_res_corr/1e9:.3f}GHz"
            )

        append_row([
            ts, "inalambrico", "inalambrico_M1", pred,
            raw.get("center_freq", ""),
            f_res,
            f_res_corr,
            df_ref_mhz,
            off if off is not None else "",
            raw.get("freq_peak_Hz", ""),
            raw.get("P_mean_dB", ""),
            raw.get("P_peak_dB", ""),
            raw.get("deltaP_dB", ""),
            raw.get("P_std_dB", ""),
            raw.get("BW_Hz", ""),
            raw.get("centroid_Hz", ""),
            "",
            raw.get("nvec_accum", ""),
            ml_label if ml_label else ""
        ])

        print(f"✔ Sweep | {estado1_txt} | f_res_corr={f_res_corr/1e9:.3f}GHz | Δf={df_ref_mhz:+.1f}MHz | ML={ml_label}")

    except KeyboardInterrupt:
        print("🛑 Interrumpido.")
        break
    except zmq.Again:
        continue
    except Exception as e:
        print("⚠️ Error:", e)
        continue



