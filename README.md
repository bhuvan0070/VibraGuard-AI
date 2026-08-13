# VibraGuard AI
## AI-Powered Rotating Machinery Condition Monitoring & Risk Assessment

VibraGuard AI converts rotating-machinery measurements into an understandable maintenance decision-support output.

It combines **3-axis vibration (X/Y/Z), RPM, temperature, time-domain features, FFT analysis, bearing-envelope diagnostics, and a Random Forest classifier** to estimate the likely machine condition, show supporting evidence, assess risk, and indicate what should be inspected next.

> **Prototype limitation:** The current ML training and validation pipeline uses physics-informed synthetic vibration data. Its results are therefore prototype/model-development evidence, not certified industrial accuracy. Real-machine validation is required before maintenance decisions.

---

## Problem

Rotating machines can develop faults before visible failure. Common conditions include:

- Mechanical imbalance
- Misalignment
- Mechanical looseness
- Resonance
- Bearing degradation

Raw vibration data does not directly answer the operator's key questions:

1. Is the machine healthy?
2. If not, what fault is most likely?
3. What evidence supports that diagnosis?
4. How severe is the condition?
5. Is the machine getting worse compared with its own baseline?
6. What should maintenance inspect next?

**VibraGuard is designed around these questions rather than only producing an anomaly score.**

---

# Solution

```text
Timestamp + X/Y/Z Acceleration + RPM + Temperature
                         │
                         ▼
              Preprocessing / Windowing
                         │
                         ▼
                 Feature Extraction
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
     Time Domain       FFT / 1X       Bearing
      Features         2X / 3X        Envelope
          └──────────────┼──────────────┘
                         ▼
                 Random Forest ML
                         │
                         ▼
              Fault + Probability
                         │
                         ▼
             Evidence + Risk Level
                         │
                         ▼
          Inspection Recommendation
                         │
                         ▼
       Machine Passport / Trend History
```

The design principle is:

> **ML predicts the likely class; signal-processing and physics-based features provide interpretable evidence for that prediction.**

---

# Key capabilities

## Fault prediction

The current demonstration covers:

- Healthy
- Mechanical Imbalance
- Misalignment
- Looseness
- Resonance
- Bearing — Outer Race
- Bearing — Inner Race
- Bearing — Rolling Element
- Bearing — Cage

## Explainable diagnosis

The dashboard reports measurable evidence including:

- RMS
- Standard deviation
- Peak amplitude
- Crest factor
- Kurtosis
- Dominant frequency
- FFT peak information
- 1X / 2X / 3X components
- Frequency-band energy
- Bearing-envelope indicators
- BPFO
- BPFI
- BSF
- FTF

Instead of:

```text
Prediction: Bearing Fault
```

the intended output is closer to:

```text
Prediction
    ↓
Supporting signal evidence
    ↓
Risk
    ↓
Likely fault/component
    ↓
Recommended inspection
```

---

# Bearing diagnosis

For a bearing with known geometry, VibraGuard derives characteristic frequencies from RPM:

| Indicator | Bearing component |
|---|---|
| **BPFO** | Outer race |
| **BPFI** | Inner race |
| **BSF** | Rolling element |
| **FTF** | Cage |

The bearing-envelope spectrum helps highlight repetitive impact-related components.

This allows the system to move beyond a generic **"Bearing Fault"** label toward a likely bearing component.

> **Limitation:** Reliable BPFO/BPFI/BSF/FTF diagnosis depends on the actual bearing geometry. Illustrative geometry in demo data must not be treated as the specification of a real machine bearing.

---

# Machine Passport — USP

A major product feature is moving beyond one-off CSV classification.

A machine can be registered and monitored against its own healthy baseline:

```text
Machine
   │
   ├── Healthy reference
   │
   ├── Inspection 1
   ├── Inspection 2
   ├── Inspection 3
   └── ...
          │
          ▼
   Condition trajectory
```

This enables:

- Machine-specific baseline comparison
- Repeated inspection uploads
- Historical feature tracking
- RMS and diagnostic trends
- Deterioration assessment
- Machine-specific context for later predictions

The goal is to answer:

> **"Is this machine changing from its own healthy condition?"**

rather than relying only on a universal threshold.

### Deterioration

Deterioration means that the machine's condition is worsening relative to its baseline/history.

RMS is one important indicator, but deterioration analysis should consider multiple changing features and diagnostic evidence rather than assuming:

```text
RMS increased once = machine is failing
```

---

# Two workflows

## 1. Fault Prediction

For a new CSV when the objective is diagnosis:

```text
Upload CSV
   ↓
Validate data
   ↓
Extract features
   ↓
FFT + envelope analysis
   ↓
Bearing characteristic analysis
   ↓
Random Forest prediction
   ↓
Fault + confidence
   ↓
Evidence + risk
   ↓
Inspection guidance
```

## 2. Machine Deterioration

For repeated monitoring of a particular machine:

```text
Register machine
      ↓
Healthy reference
      ↓
Add inspection
      ↓
Store result
      ↓
Add future inspections
      ↓
Compare against baseline/history
      ↓
Track feature changes
      ↓
Assess deterioration
```

These workflows are separate because **fault diagnosis** and **long-term condition deterioration** answer different operational questions.

---

# Input data

The project is designed around records containing:

| Field | Purpose |
|---|---|
| `timestamp` | Time ordering and historical analysis |
| `acceleration_x` | X-axis vibration |
| `acceleration_y` | Y-axis vibration |
| `acceleration_z` | Z-axis vibration |
| `rpm` | Rotational speed |
| `temperature` | Thermal operating context |

Column naming can vary depending on the supplied CSV.

### Why X/Y/Z?

Rotating-machinery vibration is directional. Different axes can capture different responses from the same machine.

VibraGuard can use the three components to derive vibration magnitude while retaining the individual axes for analysis.

---

# Signal analysis

## Time-domain features

| Feature | What it indicates |
|---|---|
| **RMS** | Overall vibration level/energy |
| **Standard deviation** | Signal variability |
| **Peak** | Maximum vibration amplitude |
| **Crest factor** | Peak relative to RMS |
| **Kurtosis** | Impulsive/sharp vibration behavior |

## Frequency-domain features

FFT analysis exposes frequency components that are difficult to identify from the raw waveform alone.

The system considers:

- Dominant frequency
- FFT peak amplitudes
- 1X rotational component
- 2X harmonic
- 3X harmonic
- Frequency-band energy

Typical diagnostic relationships include:

| Condition | Typical evidence |
|---|---|
| **Imbalance** | Strong component around rotational 1X |
| **Misalignment** | Often elevated 2X/harmonic content |
| **Looseness** | Multiple harmonics / nonlinear vibration |
| **Resonance** | Strong response near a structural/natural frequency |
| **Bearing fault** | Impulsive energy + characteristic bearing frequencies |

These are **diagnostic indicators, not absolute rules**. Actual behavior depends on machine design, operating conditions, sensor location and fault severity.

---

# AI model

## Random Forest

VibraGuard uses a Random Forest multiclass classifier.

The classifier receives engineered vibration features rather than simply treating the raw waveform as a black box.

### Why Random Forest?

- Handles nonlinear relationships
- Works with mixed time/frequency features
- Supports multiclass classification
- Provides feature-importance information
- Produces class probabilities

### Model flow

```text
CSV
 ↓
Cleaning
 ↓
Signal/window preparation
 ↓
Feature extraction
 ↓
Random Forest
 ↓
Class probabilities
 ↓
Predicted condition
```

A probability is **not certainty**. It should be interpreted together with signal evidence, RPM, temperature, severity, machine history and engineering inspection.

---

# Explainability

VibraGuard deliberately separates **classification** from **evidence**.

### ML layer

Answers:

> What condition does the model consider most likely?

### Physics/signal layer

Answers:

> What measurable behavior supports that prediction?

Example:

```text
Predicted: Mechanical Imbalance

Evidence:
• Elevated 1X component
• Dominant frequency close to rotational frequency
• Increased RMS relative to baseline

Interpretation:
Evidence is consistent with an imbalance-type condition.
```

The same principle is applied to bearing, misalignment, looseness and resonance cases.

---

# Dashboard

The Streamlit dashboard provides:

- Predicted condition
- Prediction confidence
- RPM
- RMS
- Risk assessment
- Diagnostic evidence
- Time-domain signal
- FFT spectrum
- Bearing envelope
- BPFO/BPFI/BSF/FTF analysis
- Extracted features
- ML model performance
- Feature importance
- Timestamp/trend analysis
- Engineering interpretation
- Inspection guidance
- Machine Passport
- Deterioration history

The objective is not to show graphs alone. Each analysis should answer **what the graph means and why it matters**.

---

# Validation

The current prototype uses **physics-informed synthetic vibration data** for model training and validation.

Synthetic data is useful for:

- Testing the complete pipeline
- Testing feature extraction
- Testing controlled fault patterns
- Testing model integration
- Demonstrating the dashboard

However:

> **Synthetic validation accuracy must not be presented as real-world industrial accuracy.**

The repository includes model-validation documentation and demo datasets.

Validation should be judged using:

- Held-out test performance
- Independent synthetic evaluation
- Confusion matrix
- Precision
- Recall
- F1 score
- Feature importance

Real-world performance requires appropriately labelled vibration data from actual rotating machinery.

---

# Demo datasets

The repository includes example data for testing.

```text
demo_data/
├── Healthy.csv
├── Mechanical_Imbalance.csv
├── Misalignment.csv
├── Looseness.csv
├── Resonance.csv
├── Bearing_-_Outer_Race.csv
├── Bearing_-_Inner_Race.csv
├── Bearing_-_Rolling_Element.csv
└── Bearing_-_Cage.csv
```

Machine Passport examples:

```text
demo_machines/
├── MACHINE-01/
│   ├── healthy_reference.csv
│   └── current_inspection.csv
│
└── MACHINE-02/
    ├── healthy_reference.csv
    └── current_inspection.csv
```

These datasets are for demonstration/testing and are not substitutes for field measurements.

---

# Project structure

```text
VibraGuard_Final_MVP_DualUpload/
│
├── app.py
├── machinery_monitor.py
├── requirements.txt
├── run_app.bat
├── README.md
├── MACHINE_PASSPORT_DEMO.md
├── MODEL_VALIDATION.txt
│
├── demo_data/
│   ├── Healthy.csv
│   ├── Mechanical_Imbalance.csv
│   ├── Misalignment.csv
│   ├── Looseness.csv
│   ├── Resonance.csv
│   ├── Bearing_-_Outer_Race.csv
│   ├── Bearing_-_Inner_Race.csv
│   ├── Bearing_-_Rolling_Element.csv
│   └── Bearing_-_Cage.csv
│
└── demo_machines/
    ├── MACHINE-01/
    │   ├── healthy_reference.csv
    │   └── current_inspection.csv
    │
    └── MACHINE-02/
        ├── healthy_reference.csv
        └── current_inspection.csv
```

---

# Installation

### Requirements

- Python 3.10+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python -m streamlit run app.py
```

On Windows, `run_app.bat` can also be used.

---

# Quick demo

## Fault prediction

1. Start VibraGuard.
2. Open the fault-prediction workflow.
3. Upload a file from `demo_data/`.
4. Review the predicted condition.
5. Check confidence and risk.
6. Inspect the time-domain signal.
7. Inspect the FFT spectrum.
8. For bearing cases, inspect the envelope and characteristic frequencies.
9. Read the extracted evidence and engineering interpretation.

## Machine deterioration

1. Open the Machine Passport/deterioration workflow.
2. Select/register a machine.
3. Load its healthy reference.
4. Add an inspection CSV.
5. Review feature changes.
6. Add additional inspection files.
7. Review the historical trend.

---

# Technology stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Visualization | Plotly |
| Data processing | Pandas, NumPy |
| Signal processing | SciPy |
| Machine learning | Scikit-learn |
| Classifier | Random Forest |
| Input | CSV time-series |
| Analysis | Time domain + FFT + envelope |
| Bearing diagnostics | BPFO / BPFI / BSF / FTF |
| Monitoring | Machine Passport + inspection history |

---

# Limitations

### Synthetic training/validation data
The current model is trained and validated using physics-informed synthetic vibration data. Real industrial datasets are required to establish real-world generalization.

### Bearing geometry
Reliable BPFO/BPFI/BSF/FTF analysis depends on actual bearing geometry.

### Real installation effects
Field performance can be affected by:

- Sensor mounting
- Sensor location
- Sampling rate
- Machine structure
- Load
- RPM variation
- Temperature
- Noise
- Multiple simultaneous faults

### Multi-fault conditions
A real machine may have multiple faults simultaneously. The MVP primarily treats the problem as a multiclass classification task.

### Engineering confirmation
VibraGuard is a **decision-support prototype**, not a certified safety or maintenance system. Findings should be confirmed by qualified engineering inspection.

---

# Future scope

- Training on larger real-world vibration datasets
- Machine-specific model adaptation
- Multi-fault classification
- Automatic bearing-geometry ingestion
- More robust variable-RPM analysis
- Sensor-location awareness
- Real-time accelerometer streaming
- Edge deployment
- Fleet-level monitoring
- Remaining useful life estimation
- Maintenance work-order integration
- Field validation using labelled industrial machines

---

# Why VibraGuard?

VibraGuard is not intended to be:

```text
CSV → AI → Label
```

Its intended workflow is:

```text
Raw machine data
      ↓
Signal processing
      ↓
Physical vibration indicators
      ↓
ML classification
      ↓
Evidence cross-check
      ↓
Risk assessment
      ↓
Machine-specific history
      ↓
Inspection guidance
```

The focus is therefore **explainable, machine-aware decision support** rather than classification alone.

---

## Project

**VibraGuard AI**  
**AI-Powered Rotating Machinery Condition Monitoring & Risk Assessment**

AI/engineering prototype for rotating-machinery fault diagnosis, explainable vibration analysis and machine-condition tracking.
