import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

FS = 1000
DURATION = 2.0
FAULT_TYPES = [
    "Healthy", "Mechanical Imbalance", "Misalignment", "Looseness", "Resonance",
    "Bearing - Outer Race", "Bearing - Inner Race", "Bearing - Rolling Element", "Bearing - Cage"
]
N_BALLS = 8
BALL_DIAMETER = 10.0
PITCH_DIAMETER = 50.0
CONTACT_ANGLE = 0.0

FEATURE_COLUMNS = [
    "rpm", "temperature", "x_rms", "y_rms", "z_rms", "resultant_rms",
    "x_kurtosis", "y_kurtosis", "z_kurtosis", "resultant_kurtosis", "crest_factor",
    "peak_frequency", "peak_amplitude", "1x_amplitude", "2x_amplitude", "3x_amplitude",
    "bpfo_ratio", "bpfi_ratio", "bsf_ratio", "ftf_ratio"
]

BEARING_MAP = {
    "Bearing - Outer Race": "BPFO",
    "Bearing - Inner Race": "BPFI",
    "Bearing - Rolling Element": "BSF",
    "Bearing - Cage": "FTF",
}


def bearing_frequencies(rpm):
    fr = float(rpm) / 60.0
    ratio = (BALL_DIAMETER / PITCH_DIAMETER) * np.cos(np.deg2rad(CONTACT_ANGLE))
    ftf = 0.5 * fr * (1 - ratio)
    bpfo = (N_BALLS / 2.0) * fr * (1 - ratio)
    bpfi = (N_BALLS / 2.0) * fr * (1 + ratio)
    bsf = (PITCH_DIAMETER / (2.0 * BALL_DIAMETER)) * fr * (1 - ratio ** 2)
    return bpfo, bpfi, bsf, ftf


def calculate_fft(signal):
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    centered = signal - np.mean(signal)
    spectrum = np.abs(rfft(centered)) / n
    if n > 2:
        spectrum[1:-1] *= 2
    return rfftfreq(n, 1.0 / FS), spectrum


def frequency_amplitude(freq, spec, target, bandwidth=2.0):
    mask = np.abs(freq - target) <= bandwidth
    return float(np.max(spec[mask])) if np.any(mask) else 0.0


def envelope_analysis(signal, rpm):
    # 20 Hz keeps low bearing components such as FTF in the envelope analysis
    # while retaining the synthetic high-frequency resonance band.
    low_cut, high_cut = 20.0, min(420.0, FS / 2 - 3)
    b, a = butter(4, [low_cut / (FS / 2), high_cut / (FS / 2)], btype="band")
    filtered = filtfilt(b, a, signal)
    envelope = np.abs(hilbert(filtered))
    ef, es = calculate_fft(envelope)
    bpfo, bpfi, bsf, ftf = bearing_frequencies(rpm)
    amps = {
        "BPFO": frequency_amplitude(ef, es, bpfo, 2.0),
        "BPFI": frequency_amplitude(ef, es, bpfi, 2.0),
        "BSF": frequency_amplitude(ef, es, bsf, 2.0),
        "FTF": frequency_amplitude(ef, es, ftf, 2.0),
    }
    valid = (ef >= 2) & (ef <= min(220, FS / 2 - 3))
    baseline = float(np.median(es[valid])) if np.any(valid) else 1e-9
    ratios = {k: float(v / (baseline + 1e-9)) for k, v in amps.items()}
    detected = max(ratios, key=ratios.get)
    return {
        "amplitudes": amps, "ratios": ratios, "detected": detected,
        "envelope": envelope, "frequencies": ef, "spectrum": es,
    }


def generate_signal(fault_type, t, rpm, rng=None):
    """Physics-informed synthetic vibration generator used only for the MVP dataset/demo."""
    rng = rng or np.random.default_rng()
    fr = rpm / 60.0
    duration = len(t) / FS
    severity = rng.uniform(0.65, 1.35)
    noise = rng.uniform(0.035, 0.12) * rng.normal(size=len(t))
    phase = rng.uniform(0, 2 * np.pi)
    drift = rng.uniform(-0.03, 0.03) * np.sin(2 * np.pi * rng.uniform(0.2, 1.0) * t)
    base_amp = rng.uniform(0.22, 0.34)

    if fault_type == "Healthy":
        sig = (
            base_amp * np.sin(2 * np.pi * fr * t + phase)
            + rng.uniform(0.01, 0.04) * np.sin(4 * np.pi * fr * t)
            + noise
        )

    elif fault_type == "Mechanical Imbalance":
        # Deliberately 1X-dominant. Higher harmonics are small.
        a1 = rng.uniform(0.70, 1.25) * severity
        a2 = rng.uniform(0.00, 0.08) * severity
        sig = a1 * np.sin(2 * np.pi * fr * t + phase) + a2 * np.sin(4 * np.pi * fr * t) + noise

    elif fault_type == "Misalignment":
        # 2X and 3X are intentionally substantial relative to 1X.
        a1 = rng.uniform(0.25, 0.55) * severity
        a2 = rng.uniform(0.55, 0.95) * severity
        a3 = rng.uniform(0.15, 0.42) * severity
        sig = (
            a1 * np.sin(2 * np.pi * fr * t + phase)
            + a2 * np.sin(4 * np.pi * fr * t + phase)
            + a3 * np.sin(6 * np.pi * fr * t)
            + noise
        )

    elif fault_type == "Looseness":
        a1 = rng.uniform(0.25, 0.55) * severity
        harmonics = sum(
            rng.uniform(0.10, 0.30) * severity * np.sin(2 * np.pi * k * fr * t + rng.uniform(0, 2 * np.pi))
            for k in [2, 3, 4, 5]
        )
        sig = a1 * np.sin(2 * np.pi * fr * t) + harmonics + noise

    elif fault_type == "Resonance":
        # Excitation near a speed-dependent structural resonance rather than a random
        # arbitrary dominant tone. This keeps the class physically interpretable.
        natural = rng.uniform(90, 230)
        detuning = rng.uniform(-8, 8)
        response_freq = natural + detuning
        response = rng.uniform(0.50, 1.05) * severity * np.sin(2 * np.pi * response_freq * t)
        sig = (
            base_amp * np.sin(2 * np.pi * fr * t)
            + response
            + rng.uniform(0.08, 0.18) * np.sin(2 * np.pi * 2 * response_freq * t)
            + noise
        )

    elif fault_type.startswith("Bearing"):
        bpfo, bpfi, bsf, ftf = bearing_frequencies(rpm)
        target = {
            "Bearing - Outer Race": bpfo,
            "Bearing - Inner Race": bpfi,
            "Bearing - Rolling Element": bsf,
            "Bearing - Cage": ftf,
        }[fault_type]

        carrier = rng.uniform(180, 340)
        mod = rng.uniform(0.45, 0.85) * severity
        resonance_amp = rng.uniform(0.20, 0.45) * severity
        resonance = (
            resonance_amp
            * (1 + mod * np.sin(2 * np.pi * target * t))
            * np.sin(2 * np.pi * carrier * t)
        )
        sig = base_amp * np.sin(2 * np.pi * fr * t) + resonance + noise

        # Periodic impacts at the actual characteristic frequency.
        period = 1.0 / max(target, 1e-6)
        start = rng.uniform(0, period)
        impact_times = np.arange(start, duration, period)
        for tm in impact_times:
            idx = int(tm * FS)
            if 0 <= idx < len(sig) and rng.random() < rng.uniform(0.70, 0.95):
                width = int(rng.integers(1, 4))
                sig[idx:min(idx + width, len(sig))] += rng.uniform(0.45, 1.4) * severity

    else:
        raise ValueError(f"Unknown fault type: {fault_type}")

    return sig + drift


def _axis_features(axis_signal, rpm):
    freq, spec = calculate_fft(axis_signal)
    fr = rpm / 60.0
    peak_i = int(np.argmax(spec[1:]) + 1)
    return {
        "freq": freq,
        "spec": spec,
        "peak_frequency": float(freq[peak_i]),
        "peak_amplitude": float(spec[peak_i]),
        "1x": frequency_amplitude(freq, spec, fr, 2.0),
        "2x": frequency_amplitude(freq, spec, 2 * fr, 2.0),
        "3x": frequency_amplitude(freq, spec, 3 * fr, 2.0),
    }


def extract_features_xyz(x, y, z, rpm, temperature=25.0):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    if not (len(x) == len(y) == len(z)):
        raise ValueError("X, Y and Z acceleration channels must have the same length.")

    resultant = np.sqrt(x * x + y * y + z * z)
    rms = {"X": float(np.sqrt(np.mean(x * x))), "Y": float(np.sqrt(np.mean(y * y))), "Z": float(np.sqrt(np.mean(z * z)))}
    axis_map = {"X": x, "Y": y, "Z": z}
    diagnostic_axis = max(rms, key=rms.get)
    diagnostic_signal = axis_map[diagnostic_axis]

    # IMPORTANT: use a signed physical axis for FFT/harmonics. A magnitude-only
    # resultant can create artificial 2X energy and hide a true 1X imbalance peak.
    diagnostic = _axis_features(diagnostic_signal, rpm)
    env = envelope_analysis(diagnostic_signal, rpm)

    vals = {
        "rpm": float(rpm),
        "temperature": float(temperature),
        "x_rms": rms["X"], "y_rms": rms["Y"], "z_rms": rms["Z"],
        "resultant_rms": float(np.sqrt(np.mean(resultant * resultant))),
        "x_kurtosis": float(kurtosis(x)), "y_kurtosis": float(kurtosis(y)), "z_kurtosis": float(kurtosis(z)),
        "resultant_kurtosis": float(kurtosis(resultant)),
        "crest_factor": float(np.max(np.abs(diagnostic_signal)) / (np.sqrt(np.mean(diagnostic_signal ** 2)) + 1e-9)),
        "diagnostic_axis": diagnostic_axis,
        "peak_frequency": diagnostic["peak_frequency"],
        "peak_amplitude": diagnostic["peak_amplitude"],
        "1x_amplitude": diagnostic["1x"],
        "2x_amplitude": diagnostic["2x"],
        "3x_amplitude": diagnostic["3x"],
        "bpfo_ratio": env["ratios"]["BPFO"], "bpfi_ratio": env["ratios"]["BPFI"],
        "bsf_ratio": env["ratios"]["BSF"], "ftf_ratio": env["ratios"]["FTF"],
        "bearing_peak": env["detected"],
        "fft_frequencies": diagnostic["freq"], "fft_spectrum": diagnostic["spec"],
        "envelope_frequencies": env["frequencies"], "envelope_spectrum": env["spectrum"],
        "bearing_amplitudes": env["amplitudes"],
    }
    return vals


def extract_features(signal, rpm, temperature=25.0):
    return extract_features_xyz(signal, signal * 0.15, signal * 0.10, rpm, temperature)


def build_dataset(samples_per_class=500, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(0, DURATION, 1 / FS)
    rows = []
    for label in FAULT_TYPES:
        for _ in range(samples_per_class):
            rpm = float(rng.uniform(1000, 2800))
            temp = float(rng.uniform(28, 82))
            base = generate_signal(label, t, rpm, rng)
            gains = rng.uniform(0.75, 1.15, 3)
            x = base * gains[0] + rng.normal(0, 0.035, len(t))
            y = base * rng.uniform(0.45, 0.85) * gains[1] + rng.normal(0, 0.04, len(t))
            z = base * rng.uniform(0.25, 0.65) * gains[2] + rng.normal(0, 0.045, len(t))
            f = extract_features_xyz(x, y, z, rpm, temp)
            rows.append({k: f[k] for k in FEATURE_COLUMNS} | {"label": label})
    return pd.DataFrame(rows)


def train_model(df, random_state=42):
    X = df[FEATURE_COLUMNS]
    y = df.label
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=random_state, stratify=y)
    model = RandomForestClassifier(
        n_estimators=220, max_depth=14, min_samples_leaf=4, max_features="sqrt",
        class_weight="balanced", random_state=random_state, n_jobs=-1
    )
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {
        "accuracy": accuracy_score(yte, pred),
        "precision": precision_score(yte, pred, average="macro", zero_division=0),
        "recall": recall_score(yte, pred, average="macro", zero_division=0),
        "f1": f1_score(yte, pred, average="macro", zero_division=0),
    }
    matrix = confusion_matrix(yte, pred, labels=FAULT_TYPES)
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    return model, metrics, matrix, importance, {"X_test": Xte, "y_test": yte, "pred": pred}


def predict(model, features):
    row = pd.DataFrame([[features[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    probs = model.predict_proba(row)[0]
    classes = model.classes_
    i = int(np.argmax(probs))
    return str(classes[i]), float(probs[i]), dict(zip(classes, probs))


def bearing_family_evidence(features):
    """Return conservative bearing evidence. Fundamentals are weighted more than harmonics.
    A bearing label is not allowed from a random strongest envelope peak alone.
    """
    fundamental = {
        "BPFO": float(features["bpfo_ratio"]),
        "BPFI": float(features["bpfi_ratio"]),
        "BSF": float(features["bsf_ratio"]),
        "FTF": float(features["ftf_ratio"]),
    }
    ef, es = features["envelope_frequencies"], features["envelope_spectrum"]
    targets = dict(zip(["BPFO", "BPFI", "BSF", "FTF"], bearing_frequencies(features["rpm"])))
    valid = (ef >= 2) & (ef <= min(220, FS / 2 - 3))
    baseline = float(np.median(es[valid])) if np.any(valid) else 1e-9
    scores, details = {}, {}
    for key, target in targets.items():
        harmonic_scores = []
        for h in (2, 3):
            amp = frequency_amplitude(ef, es, target * h, 1.5)
            harmonic_scores.append(float(amp / (baseline + 1e-9)))
        # Fundamental evidence is decisive; harmonics only support it.
        score = fundamental[key] + 0.25 * max(harmonic_scores, default=0.0)
        scores[key] = score
        details[key] = {"fundamental": fundamental[key], "harmonic_support": max(harmonic_scores, default=0.0)}
    return scores, details


def bearing_diagnosis(features, minimum_ratio=8.0, preferred_key=None):
    fundamental = {"BPFO":features["bpfo_ratio"],"BPFI":features["bpfi_ratio"],"BSF":features["bsf_ratio"],"FTF":features["ftf_ratio"]}
    scores, details = bearing_family_evidence(features)
    key = max(scores, key=scores.get)
    # A preferred ML bearing class may only win when its actual fundamental is strong.
    if preferred_key in fundamental and fundamental[preferred_key] >= minimum_ratio:
        # If the model-selected bearing component has its own strong characteristic
        # frequency, do not let a stronger unrelated envelope peak override it.
        # This is especially important when neighboring bearing frequencies leak
        # into the envelope spectrum.
        key = preferred_key
    labels={"BPFO":"Outer Race","BPFI":"Inner Race","BSF":"Rolling Element","FTF":"Cage"}
    if fundamental[key] < minimum_ratio:
        return None, "No strong bearing signature", scores[key], fundamental
    return key, labels[key], scores[key], fundamental

def reconcile_prediction(model_prediction, features, confidence=0.0):
    """Conservative fusion: physics can veto an unsupported bearing claim."""
    one, two, three = features["1x_amplitude"], features["2x_amplitude"], features["3x_amplitude"]
    ratios = {"BPFO":features["bpfo_ratio"],"BPFI":features["bpfi_ratio"],"BSF":features["bsf_ratio"],"FTF":features["ftf_ratio"]}
    strongest = max(ratios, key=ratios.get)
    strongest_ratio = ratios[strongest]
    bearing_impulsive = features["resultant_kurtosis"] > 3.0 or features["crest_factor"] > 3.5
    reverse = {"BPFO":"Bearing - Outer Race", "BPFI":"Bearing - Inner Race", "BSF":"Bearing - Rolling Element", "FTF":"Bearing - Cage"}

    # Never create a bearing diagnosis from envelope energy alone.
    if bearing_impulsive:
        model_key = BEARING_MAP.get(model_prediction)
        # A model-selected bearing component is accepted only when its own
        # characteristic frequency has strong fundamental evidence. Do not let
        # leakage from a neighboring bearing frequency automatically override it.
        if model_key and ratios[model_key] >= 8.0:
            # Prefer the model-selected component when its own characteristic
            # frequency is strong and the classifier has reasonable confidence.
            # Otherwise use the strongest physical characteristic.
            if confidence >= 0.70 or ratios[model_key] >= 0.90 * strongest_ratio:
                return model_prediction, f"ML + bearing evidence support {model_key}; fundamental envelope evidence = {ratios[model_key]:.1f}× baseline"
        if strongest_ratio >= 8.0:
            return reverse[strongest], f"Engineering bearing evidence supports {strongest}; fundamental envelope evidence = {strongest_ratio:.1f}× baseline"

    # Rotational faults are decided from signed-axis harmonics.
    if one > 0.40 and one > 2.5 * max(two, three, 1e-9):
        return "Mechanical Imbalance", f"Signed-axis FFT shows clear 1X dominance ({one:.3f} vs 2X {two:.3f})"
    if two > 0.35 and two > 0.85 * max(one, 1e-9) and three > 0.10:
        return "Misalignment", f"Signed-axis FFT shows strong 2X/3X content (2X={two:.3f}, 3X={three:.3f})"
    if (two > 0.25 or three > 0.18) and max(two, three) > 0.35 * max(one, 1e-9):
        return "Looseness", "Multiple rotational harmonics are present without a clean 1X-only pattern"

    return model_prediction, "ML prediction retained; no engineering signature was strong enough to override it"

def analyze_result(features, predicted_fault, confidence, temperature=None):
    evidence = []
    one, two, three = features["1x_amplitude"], features["2x_amplitude"], features["3x_amplitude"]
    axis = features.get("diagnostic_axis", "selected axis")

    if predicted_fault == "Mechanical Imbalance":
        ratio_1x = one / (max(two, three) + 1e-9)
        if one > 0.35:
            evidence.append(f"Strong 1X rotational component on {axis} axis ({one:.3f})")
        if ratio_1x > 2.0:
            evidence.append(f"1X is about {ratio_1x:.1f}× stronger than the higher harmonics")
        evidence.append("Pattern is consistent with uneven rotor mass distribution")

    elif predicted_fault == "Misalignment":
        if two > one * 0.75:
            evidence.append(f"2X is elevated relative to 1X ({two:.3f} vs {one:.3f})")
        if three > one * 0.25:
            evidence.append("3X harmonic is also present")
        evidence.append("Pattern is consistent with shaft/coupling misalignment")

    elif predicted_fault == "Looseness":
        if max(two, three) > one * 0.35:
            evidence.append("Multiple rotational harmonics are present")
        evidence.append("Higher-order harmonic content supports a looseness indication")

    elif predicted_fault == "Resonance":
        evidence.append(f"Dominant response occurs at {features['peak_frequency']:.1f} Hz, away from the 1X marker")
        evidence.append("Broad spectral response is consistent with structural amplification")

    elif predicted_fault.startswith("Bearing"):
        key, loc, ratio, ratios = bearing_diagnosis(features, preferred_key=BEARING_MAP[predicted_fault])
        if features["resultant_kurtosis"] > 3:
            evidence.append("High resultant kurtosis indicates impulsive vibration")
        if features["crest_factor"] > 4:
            evidence.append("High crest factor indicates repeated impact events")
        expected = BEARING_MAP[predicted_fault]
        evidence.append(f"Model diagnosis points to {loc}; checking {expected} characteristic frequency")
        if key == expected and ratio >= 3:
            evidence.append(f"{expected} is the strongest bearing indicator at {ratio:.1f}× envelope baseline")
        else:
            evidence.append(f"{expected} evidence is {ratios[expected]:.1f}× baseline; bearing component should be confirmed")

    else:
        evidence.append("Vibration remains comparatively stable with no dominant fault signature")

    if temperature is not None:
        if temperature >= 85:
            evidence.append("Temperature is elevated")
        elif temperature >= 70:
            evidence.append("Temperature is above the demo healthy baseline")

    if predicted_fault == "Healthy":
        score = 10 + 20 * confidence
    else:
        score = 35 + 35 * confidence
    if features["resultant_kurtosis"] > 5:
        score += 8
    if temperature is not None and temperature >= 70:
        score += 7
    score = int(np.clip(score, 0, 100))
    severity = "LOW" if score < 35 else "MEDIUM" if score < 65 else "HIGH"

    rec = {
        "Healthy": "Continue routine monitoring; no immediate corrective action indicated.",
        "Mechanical Imbalance": "Inspect rotor balance, mounting and coupling condition. Verify the dominant 1X response against the machine's normal baseline.",
        "Misalignment": "Inspect shaft/coupling alignment, soft-foot and mounting condition; check the 2X/3X pattern.",
        "Looseness": "Inspect fasteners, mounting, baseplate and bearing housing for looseness and repeated harmonic content.",
        "Resonance": "Compare operating speed with known natural frequencies; inspect stiffness, mounting and structural response.",
        "Bearing - Outer Race": "Inspect the outer race, lubrication and bearing housing; verify BPFO using the actual bearing specification.",
        "Bearing - Inner Race": "Inspect the inner race, shaft fit and lubrication; verify BPFI using the actual bearing specification.",
        "Bearing - Rolling Element": "Inspect rolling elements and lubrication; verify BSF using the actual bearing specification.",
        "Bearing - Cage": "Inspect cage/retainer condition and lubrication; verify FTF using the actual bearing specification.",
    }
    location = None
    bearing_key = None
    if predicted_fault.startswith("Bearing"):
        bearing_key, location, _, _ = bearing_diagnosis(features, preferred_key=BEARING_MAP[predicted_fault])
        if location == "No strong bearing signature":
            location = BEARING_MAP[predicted_fault]
            location = {"BPFO": "Outer Race", "BPFI": "Inner Race", "BSF": "Rolling Element", "FTF": "Cage"}[location]
    return {
        "risk_score": score, "severity": severity, "evidence": evidence,
        "recommendation": rec[predicted_fault], "bearing_location": location,
        "bearing_frequency": bearing_key if predicted_fault.startswith("Bearing") else None,
    }


def create_demo_case(fault_type="Bearing - Inner Race", rpm=1950, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(0, DURATION, 1 / FS)
    base = generate_signal(fault_type, t, rpm, rng)
    x = base * rng.uniform(0.9, 1.1) + rng.normal(0, 0.03, len(t))
    y = base * rng.uniform(0.45, 0.8) + rng.normal(0, 0.035, len(t))
    z = base * rng.uniform(0.3, 0.6) + rng.normal(0, 0.04, len(t))
    temp = float(rng.uniform(62, 76))
    return t, x, y, z, temp
