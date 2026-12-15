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
MENSAJE_FUERA_N78 = "Antena fuera de la banda 5G n78"

F_START = 3.30e9
F_STOP  = 3.80e9
F_STEP  = 5e6
RESET_TOL = 2 * F_STEP

# Calidad / “hay señal”
DELTA_P_TH = 10.0
P_PEAK_MIN = -80.0

# ===== Shift sin conocer nominal =====
F_REF = 3.55e9      # centro de n78
DF_TH = 20e6        # umbral para NearCenter vs AwayFromCenter

# Si quieres "shift real" vs baseline (primera medición), activa esto:
USE_BASELINE = False
baseline_f_res_corr = None

# =========================
# MODELOS (opcional)
# =========================
MODELOS = {
    "inalambrico": {
        "modelo": ["modelos_guardados/modelos inalambricos/modelo_randomforest_wireless.pkl"],
        "scaler": ["modelos_guardados/modelos inalambricos/scaler_wireless.pkl"],
        "features": [
            "freq_peak_Hz",
            "P_peak_dB",
            "P_mean_dB",
            "P_std_dB",
            "BW_Hz",
            "centroid_Hz",
        ],
    }
}

USE_ML = False  # pon True si ya tienes modelo+scaler listos y consistentes

# =========================
# ZMQ
# =========================
ctx = zmq.Context()
socket = ctx.socket(zmq.SUB)
socket.connect(ZMQ_ADDR)
socket.setsockopt_string(zmq.SUBSCRIBE, "")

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

os.makedirs(BASE_DIR, exist_ok=True)
if not os.path.exists(LOG_PATH):
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(HEADER)

print("🧠 Inferencia iniciada")
print(f"📂 Log: {LOG_PATH}")
print(f"📡 Ref shift: {F_REF/1e9:.3f} GHz | USE_BASELINE={USE_BASELINE} | USE_ML={USE_ML}")

# =========================
# Cargar modelos (si aplica)
# =========================
modelos = []
if USE_ML:
    try:
        for mpath, spath in zip(MODELOS["inalambrico"]["modelo"], MODELOS["inalambrico"]["scaler"]):
            if os.path.exists(mpath) and os.path.exists(spath):
                modelos.append((joblib.load(mpath), joblib.load(spath)))
            else:
                print(f"⚠️ No existe modelo/scaler: {mpath} | {spath}")
    except Exception as e:
        print("⚠️ Error cargando modelos:", e)
        modelos = []
        USE_ML = False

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

def append_row(row):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())

def sweep_reset(fc, last_fc):
    return (last_fc is not None) and (fc < last_fc - RESET_TOL) and (abs(fc - F_START) < 3*F_STEP)

def compute_f_res(points):
    if not points:
        return None, None
    best = max(points, key=lambda x: x["P_peak"])
    return best["fc"], best

def infer_ml_one(row_dict):
    if (not USE_ML) or (len(modelos) == 0):
        return None
    try:
        feats = MODELOS["inalambrico"]["features"]
        df = pd.DataFrame([{k: row_dict.get(k, None) for k in feats}])
        for c in feats:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if df.isna().any(axis=1).iloc[0]:
            return None

        X = df[feats].values
        modelo, scaler = modelos[0]
        Xs = scaler.transform(X)
        pred = modelo.predict(Xs)[0]
        return str(pred)
    except Exception as e:
        print("⚠️ ML error:", e)
        return None

# =========================
# SWEEP STATE
# =========================
sweep_points = []
last_fc = None
last_live = 0.0
last_activity = time.time()

# Estimación offset (CFO) si no viene en JSON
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

        # Offset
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
                "", "", "",  # f_res, f_res_corr, df_ref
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

        # ---- SWEEP acumular ----
        if (dP >= DELTA_P_TH) and (Ppk > P_PEAK_MIN):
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

        # ===== fin sweep =====
        f_res, best = compute_f_res(sweep_points)
        sweep_points = []
        ts = datetime.now().isoformat(timespec="seconds")

        if f_res is None or best is None:
            pred = "Estado0:NoSignal"
            append_row([ts,"inalambrico","inalambrico_M1",pred,"","","","","","","","","","","","","",""])
            print("⚠️ NoSignal")
            continue

        raw = best["raw"]
        off = best.get("freq_offset_hz", None)

        # f_res corregida
        f_res_corr = f_res
        if off is not None:
            f_res_corr = f_res - off

        # Estado 1: banda
        inband = (N78_MIN_HZ <= f_res_corr <= N78_MAX_HZ)
        if not inband:
            pred = f"Estado1:OutOfBand | f_res={f_res_corr/1e9:.3f}GHz"
            append_row([
                ts, "inalambrico", "inalambrico_M1", pred,
                raw.get("center_freq",""),
                f_res,
                f_res_corr,
                "",
                off if off is not None else "",
                raw.get("freq_peak_Hz",""),
                raw.get("P_mean_dB",""),
                raw.get("P_peak_dB",""),
                raw.get("deltaP_dB",""),
                raw.get("P_std_dB",""),
                raw.get("BW_Hz",""),
                raw.get("centroid_Hz",""),
                raw.get("minS11_dB",""),
                raw.get("nvec_accum",""),
                ""
            ])
            print(f"✖ Sweep | {pred}")
            continue

        # Estado 2: shift relativo
        if USE_BASELINE:
            if baseline_f_res_corr is None:
                baseline_f_res_corr = f_res_corr
            df_ref_mhz = (f_res_corr - baseline_f_res_corr) / 1e6
        else:
            df_ref_mhz = (f_res_corr - F_REF) / 1e6

        shifted = abs(df_ref_mhz) > (DF_TH / 1e6)
        estado2 = "Shifted" if shifted else "NotShifted"

        # Estado 3: ML (opcional)
        raw_ml = dict(raw)
        raw_ml["freq_peak_Hz"] = f_res_corr
        ml_label = infer_ml_one(raw_ml)

        if USE_ML and ml_label:
            pred = f"Estado3:ML={ml_label} | Estado2:{estado2} ({df_ref_mhz:+.1f}MHz) | f_res={f_res_corr/1e9:.3f}GHz"
        else:
            pred = f"Estado2:{estado2} ({df_ref_mhz:+.1f}MHz) | f_res={f_res_corr/1e9:.3f}GHz"

        append_row([
            ts, "inalambrico", "inalambrico_M1", pred,
            raw.get("center_freq",""),
            f_res,
            f_res_corr,
            f"{df_ref_mhz:.1f}",
            off if off is not None else "",
            raw.get("freq_peak_Hz",""),
            raw.get("P_mean_dB",""),
            raw.get("P_peak_dB",""),
            raw.get("deltaP_dB",""),
            raw.get("P_std_dB",""),
            raw.get("BW_Hz",""),
            raw.get("centroid_Hz",""),
            raw.get("minS11_dB",""),
            raw.get("nvec_accum",""),
            ml_label if ml_label else ""
        ])

        print(f"✔ Sweep OK | f_res_corr={f_res_corr/1e9:.3f} GHz | Δf_ref={df_ref_mhz:+.1f} MHz | ML={ml_label if ml_label else 'N/A'}")

    except KeyboardInterrupt:
        print("🛑 Interrumpido.")
        break
    except Exception as e:
        print("⚠️ Error:", e)
        continue


