import zmq, joblib, pandas as pd, json, os, csv, time
from datetime import datetime

# =========================
# CONFIGURACIÓN GENERAL
# =========================
ZMQ_PORT = 6000
ZMQ_ADDR = f"tcp://localhost:{ZMQ_PORT}"

BASE_DIR = r"C:\Users\marto\OneDrive\Escritorio\tesis antenas simuladas\tesisentrenamiento\inferencia"
LOG_PATH = os.path.join(BASE_DIR, "diagnostico_log_v2.csv")

LIVE_LOG_EVERY_SEC = 1.0
SWEEP_TIMEOUT_SEC = 12.0
MAX_SWEEP_POINTS = 3000

# =========================
# REGLAS RF
# =========================
N78_MIN_HZ = 3.3e9
N78_MAX_HZ = 3.8e9

F_START = 3.30e9
F_STOP  = 3.80e9
F_STEP  = 5e6
RESET_TOL = 2 * F_STEP

# -------------------------
# Estado 0 (fallback): heurística por potencia (solo si NO llega signal_state)
# -------------------------
P_MEAN_PRESENT_TH = -30.0
P_MEAN_NOISE_TH   = -36.0
DELTA_P_TH        = 8.0
LEAK_DELTA_P_TH   = 10.0
P_PEAK_MIN = -80.0

# -------------------------
# Estado 2: shift
# -------------------------
F_REF = 3.55e9
DF_TH = 20e6

USE_BASELINE = False
baseline_f_res_corr = None

# =========================
# MODELO NUEVO (tu RF entrenado con CSVs)
# =========================
MODEL_DIR = r"C:\Users\marto\OneDrive\Escritorio\tesis antenas simuladas\tesisentrenamiento\modelos_guardados\modelos inalambricos"
MODEL_PKL  = os.path.join(MODEL_DIR, "rf_antenas.pkl")
MODEL_META = os.path.join(MODEL_DIR, "rf_antenas_metadata.json")

# scaler opcional (solo si existe)
MODEL_SCALER = os.path.join(MODEL_DIR, "scaler_wireles.pkl")

# Si quieres desactivar ML manualmente:
FORCE_DISABLE_ML = False

# =========================
# ZMQ
# =========================
ctx = zmq.Context()
socket = ctx.socket(zmq.SUB)
socket.connect(ZMQ_ADDR)
socket.setsockopt_string(zmq.SUBSCRIBE, "")
socket.setsockopt(zmq.RCVTIMEO, 2000)

# =========================
# CSV
# =========================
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
    """Fila vacía segura con longitud EXACTA = HEADER."""
    row = [""] * len(HEADER)
    row[0] = ts
    row[1] = "inalambrico"
    row[2] = "inalambrico_M1"
    row[3] = pred
    return row

os.makedirs(BASE_DIR, exist_ok=True)
if not os.path.exists(LOG_PATH):
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(HEADER)

print("🧠 Inferencia iniciada")
print(f"📂 Log: {LOG_PATH}")
print(f"📡 Ref shift: {F_REF/1e9:.3f} GHz | USE_BASELINE={USE_BASELINE}")
print("✅ Prioridad Estado0: usar signal_state del extractor si existe (NoSignal / Leakage/Spur / SignalDetected)")

# =========================
# CARGA ML (PKL + METADATA + SCALER opcional)
# =========================
USE_ML = False
ml_model = None
ml_scaler = None
ml_features = None

def load_ml():
    global USE_ML, ml_model, ml_scaler, ml_features
    if FORCE_DISABLE_ML:
        print("⚠️ ML desactivado por FORCE_DISABLE_ML.")
        return

    if not (os.path.exists(MODEL_PKL) and os.path.exists(MODEL_META)):
        print(f"⚠️ No se encontró modelo/meta: {MODEL_PKL} | {MODEL_META}")
        return

    try:
        ml_model = joblib.load(MODEL_PKL)
        meta = json.load(open(MODEL_META, "r", encoding="utf-8"))
        ml_features = meta.get("features", None)

        if not ml_features or not isinstance(ml_features, list):
            print("⚠️ metadata.json no tiene lista 'features'. ML desactivado.")
            ml_model = None
            return

        if os.path.exists(MODEL_SCALER):
            try:
                ml_scaler = joblib.load(MODEL_SCALER)
                print(f"✅ Scaler cargado: {MODEL_SCALER}")
            except Exception as e:
                print(f"⚠️ No se pudo cargar scaler, seguiré SIN scaler. Error: {e}")
                ml_scaler = None
        else:
            ml_scaler = None
            print("ℹ️ No hay scaler. Asumo modelo entrenado sin scaler (OK).")

        USE_ML = True
        print(f"✅ ML activo. Modelo: {os.path.basename(MODEL_PKL)}")
        print(f"✅ Features ML ({len(ml_features)}): {ml_features}")

    except Exception as e:
        print("⚠️ Error cargando ML:", e)
        USE_ML = False
        ml_model = None
        ml_scaler = None
        ml_features = None

load_ml()

# =========================
# HELPERS
# =========================
def safe_float(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except:
        return None

def safe_str(x):
    try:
        if x is None:
            return ""
        return str(x)
    except:
        return ""

def append_row(row):
    if len(row) != len(HEADER):
        print(f"⚠️ append_row: columnas={len(row)} pero HEADER={len(HEADER)} (se omitió fila)")
        return
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())

def sweep_reset(fc, last_fc):
    return (last_fc is not None) and (fc < last_fc - RESET_TOL) and (abs(fc - F_START) < 3 * F_STEP)

def compute_f_res(points):
    if not points:
        return None, None
    best = max(points, key=lambda x: x["P_peak"])
    return best["fc"], best

def infer_ml_from_features(feature_dict):
    """
    feature_dict: dict con los valores ya calculados (incluye f_res_corr_Hz, df_ref_MHz, etc)
    """
    if (not USE_ML) or (ml_model is None) or (ml_features is None):
        return None
    try:
        df = pd.DataFrame([{k: feature_dict.get(k, None) for k in ml_features}])
        for c in ml_features:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if df.isna().any(axis=1).iloc[0]:
            return None

        X = df[ml_features].values
        if ml_scaler is not None:
            X = ml_scaler.transform(X)

        pred = ml_model.predict(X)[0]
        return str(pred)
    except Exception as e:
        print("⚠️ ML error:", e)
        return None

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

def estado0_desde_signal_state(signal_state, Pm=None, dP=None, extra=None):
    ss = safe_str(signal_state).strip().lower()

    if ss == "nosignal":
        return ("Estado0:NoSignal", "signal_state=NoSignal")
    if "leakage" in ss or "spur" in ss:
        return ("Estado0b:Leakage/NoAntenna", f"signal_state={signal_state}")
    if ss == "signaldetected":
        det = "signal_state=SignalDetected"
        if Pm is not None and dP is not None:
            det += f" | Pm={Pm:.1f} dB ΔP={dP:.1f} dB"
        if extra:
            det += f" | {extra}"
        return ("Estado0:SignalDetected", det)

    return (None, None)

# =========================
# SWEEP STATE
# =========================
sweep_points = []
last_fc = None
last_live = 0.0
last_activity = time.time()

offset_ema = None
OFFSET_ALPHA = 0.15

# =========================
# LOOP
# =========================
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
        nacc = data.get("nvec_accum", "")

        # Estado robusto del extractor (si existe)
        signal_state = data.get("signal_state", None)
        snr_peak_dB = safe_float(data.get("snr_peak_dB"))
        center_boost_dB = safe_float(data.get("center_boost_dB"))
        peak_is_edge = data.get("peak_is_edge", None)

        # Offset (si extractor no manda, estimamos)
        freq_offset_hz = safe_float(data.get("freq_offset_hz"))
        if freq_offset_hz is None and (fc is not None) and (fpk is not None):
            inst_off = (fpk - fc)
            if offset_ema is None:
                offset_ema = inst_off
            else:
                offset_ema = (1 - OFFSET_ALPHA) * offset_ema + OFFSET_ALPHA * inst_off
            freq_offset_hz = offset_ema

        if None in (fc, Ppk, Pm, dP):
            continue

        # ---- LIVE LOG ----
        if (now - last_live) >= LIVE_LOG_EVERY_SEC:
            last_live = now
            append_row([
                datetime.now().isoformat(timespec="seconds"),
                "inalambrico", "inalambrico_M1", "LIVE",
                fc,
                "", "", "",
                freq_offset_hz if freq_offset_hz is not None else "",
                fpk if fpk is not None else "",
                Pm, Ppk, dP,
                data.get("P_std_dB", ""),
                data.get("BW_Hz", ""),
                data.get("centroid_Hz", ""),
                data.get("minS11_dB", ""),
                nacc,
                ""
            ])

        # =========================
        # Estado 0 por signal_state (principal)
        # =========================
        extra_det = []
        if snr_peak_dB is not None:
            extra_det.append(f"snr={snr_peak_dB:.1f}dB")
        if center_boost_dB is not None:
            extra_det.append(f"cboost={center_boost_dB:.1f}dB")
        if peak_is_edge is not None:
            extra_det.append(f"edge={int(bool(peak_is_edge))}")
        extra_det_txt = " ".join(extra_det) if extra_det else None

        e0_label, e0_det = estado0_desde_signal_state(signal_state, Pm=Pm, dP=dP, extra=extra_det_txt)

        # Fallback si no llega signal_state
        if e0_label is None:
            e0_label, e0_det = estado0_fallback_por_potencia(Pm, Ppk, dP)

        # =========================
        # Acumular SWEEP solo si hay señal real
        # =========================
        if e0_label == "Estado0:SignalDetected" and (Ppk > P_PEAK_MIN):
            sweep_points.append({
                "fc": fc,
                "P_peak": Ppk,
                "raw": data,
                "freq_offset_hz": freq_offset_hz
            })

        if len(sweep_points) > MAX_SWEEP_POINTS:
            sweep_points = sweep_points[-MAX_SWEEP_POINTS:]

        # ---- fin sweep ----
        end_sweep = sweep_reset(fc, last_fc) or ((now - last_activity) > SWEEP_TIMEOUT_SEC)
        last_fc = fc
        last_activity = now

        if not end_sweep:
            continue

        # ===== resolver sweep =====
        f_res, best = compute_f_res(sweep_points)
        sweep_points = []
        ts = datetime.now().isoformat(timespec="seconds")

        if f_res is None or best is None:
            pred = "Estado0:NoSignal | no hubo puntos SignalDetected en sweep"
            append_row(blank_row(ts, pred))
            print(f"🟥 {pred}")
            continue

        raw = best["raw"]
        off = best.get("freq_offset_hz", None)

        f_res_corr = f_res
        if off is not None:
            f_res_corr = f_res - off

        # Estado 0 final del sweep (sobre el BEST)
        Pm_best  = safe_float(raw.get("P_mean_dB"))
        Ppk_best = safe_float(raw.get("P_peak_dB"))
        dP_best  = safe_float(raw.get("deltaP_dB"))
        ss_best  = raw.get("signal_state", None)

        extra_det2 = []
        snr2 = safe_float(raw.get("snr_peak_dB"))
        cb2  = safe_float(raw.get("center_boost_dB"))
        ed2  = raw.get("peak_is_edge", None)
        if snr2 is not None:
            extra_det2.append(f"snr={snr2:.1f}dB")
        if cb2 is not None:
            extra_det2.append(f"cboost={cb2:.1f}dB")
        if ed2 is not None:
            extra_det2.append(f"edge={int(bool(ed2))}")
        extra_det2_txt = " ".join(extra_det2) if extra_det2 else None

        e0_label2, e0_det2 = estado0_desde_signal_state(ss_best, Pm=Pm_best, dP=dP_best, extra=extra_det2_txt)
        if e0_label2 is None:
            e0_label2, e0_det2 = estado0_fallback_por_potencia(Pm_best, Ppk_best, dP_best)

        if e0_label2 in ("Estado0:NoSignal", "Estado0b:Leakage/NoAntenna"):
            pred = f"{e0_label2} | {e0_det2}"
            row = blank_row(ts, pred)
            # metemos lo que podamos (telemetría del best)
            row[4]  = raw.get("center_freq", "")
            row[5]  = f_res
            row[6]  = f_res_corr
            row[8]  = off if off is not None else ""
            row[9]  = raw.get("freq_peak_Hz", "")
            row[10] = raw.get("P_mean_dB", "")
            row[11] = raw.get("P_peak_dB", "")
            row[12] = raw.get("deltaP_dB", "")
            row[13] = raw.get("P_std_dB", "")
            row[14] = raw.get("BW_Hz", "")
            row[15] = raw.get("centroid_Hz", "")
            row[16] = raw.get("minS11_dB", "")
            row[17] = raw.get("nvec_accum", "")
            append_row(row)
            print(f"🟥 {pred}")
            continue

        # -------- Estado 1: banda n78 --------
        inband = (N78_MIN_HZ <= f_res_corr <= N78_MAX_HZ)
        if not inband:
            pred = f"Estado1:OutOfBand | f_res={f_res_corr/1e9:.3f}GHz"
            row = blank_row(ts, pred)
            row[4]  = raw.get("center_freq", "")
            row[5]  = f_res
            row[6]  = f_res_corr
            row[8]  = off if off is not None else ""
            row[9]  = raw.get("freq_peak_Hz", "")
            row[10] = raw.get("P_mean_dB", "")
            row[11] = raw.get("P_peak_dB", "")
            row[12] = raw.get("deltaP_dB", "")
            row[13] = raw.get("P_std_dB", "")
            row[14] = raw.get("BW_Hz", "")
            row[15] = raw.get("centroid_Hz", "")
            row[16] = raw.get("minS11_dB", "")
            row[17] = raw.get("nvec_accum", "")
            append_row(row)
            print(f"✖ Sweep | {pred}")
            continue

        # -------- Estado 2: shift --------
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

        abs_df = abs(df_ref_mhz)
        if abs_df <= 10.0:
            clase_regla = "OK_n78"
        elif abs_df <= 60.0:
            clase_regla = "Falla_Shift_n78"
        else:
            clase_regla = "NoN78_o_FallaSevera"

        # =========================
        # Estado 3: ML (usando features del SWEEP, no del raw)
        # =========================
        feature_dict = {
            # valores calculados
            "f_res_corr_Hz": f_res_corr,
            "df_ref_MHz": df_ref_mhz,
            # valores del BEST
            "P_mean_dB": Pm_best,
            "P_peak_dB": Ppk_best,
            "deltaP_dB": dP_best,
            "nvec_accum": safe_float(raw.get("nvec_accum")),
            # extras por si tu metadata los usa
            "BW_Hz": safe_float(raw.get("BW_Hz")),
            "P_std_dB": safe_float(raw.get("P_std_dB")),
            "centroid_Hz": safe_float(raw.get("centroid_Hz")),
            "freq_peak_Hz": safe_float(raw.get("freq_peak_Hz")),
            "center_freq": safe_float(raw.get("center_freq")),
        }

        ml_label = infer_ml_from_features(feature_dict)

        if USE_ML and ml_label:
            pred = (
                f"Estado3:ML={ml_label} | {clase_regla} | "
                f"Estado2:{estado2} ({df_ref_mhz:+.1f}MHz vs {ref_txt}) | "
                f"f_res={f_res_corr/1e9:.3f}GHz"
            )
        else:
            pred = (
                f"{clase_regla} | "
                f"Estado2:{estado2} ({df_ref_mhz:+.1f}MHz vs {ref_txt}) | "
                f"f_res={f_res_corr/1e9:.3f}GHz"
            )

        # Guardar fila final completa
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
            raw.get("minS11_dB", ""),
            raw.get("nvec_accum", ""),
            ml_label if ml_label else ""
        ])

        print(
            f"✔ Sweep OK | f_res_corr={f_res_corr/1e9:.3f} GHz | "
            f"Δf_ref={df_ref_mhz:+.1f} MHz ({ref_txt}) | "
            f"{clase_regla} | ML={ml_label if ml_label else 'N/A'}"
        )

    except KeyboardInterrupt:
        print("🛑 Interrumpido.")
        break
    except zmq.Again:
        continue
    except Exception as e:
        print("⚠️ Error:", e)
        continue

