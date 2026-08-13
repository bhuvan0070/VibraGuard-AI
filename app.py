import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

from machinery_monitor import *

st.set_page_config(page_title="VibraGuard AI", page_icon="⚙", layout="wide", initial_sidebar_state="expanded")

# ============================================================
# INDUSTRIAL UI
# ============================================================
st.markdown("""
<style>
:root{--bg:#061019;--panel:#0d1923;--line:#24404e;--amber:#ffb000;--cyan:#27d3e6;--red:#ff5b5b;--green:#36d98b;--text:#e9f2f6;--muted:#8ea4b0}
.stApp{background:radial-gradient(circle at 12% 0%,#18303d 0,#07121a 38%,#040a0f 100%);color:var(--text)}
section[data-testid="stSidebar"]{background:#07131c;border-right:1px solid #1e3744}
.block-container{max-width:1480px;padding-top:1.15rem}
.vg-title{font-size:2.25rem;font-weight:900;letter-spacing:.01em;margin:0;color:#f4f8fa}.vg-sub{color:var(--muted);margin:.15rem 0 1rem}
.eyebrow{font-size:.70rem;letter-spacing:.17em;color:var(--amber);font-weight:900;text-transform:uppercase}
.card{background:linear-gradient(145deg,#10212d,#09151e);border:1px solid #23404e;border-radius:15px;padding:18px;box-shadow:0 9px 28px rgba(0,0,0,.22);height:100%}
.big{font-size:1.55rem;font-weight:900}.muted{color:var(--muted)}.small{font-size:.82rem}
.metric-label{font-size:.70rem;color:var(--muted);text-transform:uppercase;letter-spacing:.11em}.metric{font-size:1.6rem;font-weight:900;color:#f5f8fa}
.evidence{background:#0b1922;border:1px solid #203a48;border-left:4px solid var(--cyan);border-radius:8px;padding:10px 12px;margin:6px 0}
.action{background:#111e26;border:1px solid #34424a;border-left:4px solid var(--amber);border-radius:9px;padding:13px 15px;margin:7px 0}
.danger{border-left:4px solid var(--red)}.ok{border-left:4px solid var(--green)}
.section{font-size:1.1rem;font-weight:800;margin:1rem 0 .55rem}.foot{color:#6f8793;font-size:.72rem;margin-top:20px}
div[data-testid="stMetric"]{background:#0d1b25;border:1px solid #203a48;padding:10px 13px;border-radius:10px}
</style>
""", unsafe_allow_html=True)

# ============================================================
# MODEL
# ============================================================
@st.cache_resource(show_spinner=False)
def get_model():
    # 500 recordings/class = 4,500 synthetic recordings.
    # Validation remains explicitly synthetic and is not presented as industrial accuracy.
    df = build_dataset(samples_per_class=500, seed=42)
    return train_model(df)

with st.spinner("Building RPM-aware vibration intelligence engine…"):
    model, metrics, matrix, importance, split_info = get_model()

# ============================================================
# DATA HELPERS
# ============================================================
def normalize_columns(df):
    aliases = {
        "timestamp":["timestamp","time","datetime","date"],
        "accel_x":["accel_x","acceleration_x","acceleration x","accel x","x","x_acceleration"],
        "accel_y":["accel_y","acceleration_y","acceleration y","accel y","y","y_acceleration"],
        "accel_z":["accel_z","acceleration_z","acceleration z","accel z","z","z_acceleration"],
        "rpm":["rpm","speed","rotational_speed"],
        "temperature":["temperature","temp","temperature_c","temp_c"],
        "label":["label","fault","fault_type","condition","expected_fault"]
    }
    lookup={str(c).strip().lower():c for c in df.columns}
    out={}
    for target,names in aliases.items():
        for n in names:
            if n.lower() in lookup:
                out[target]=lookup[n.lower()]; break
    missing=[k for k in ["accel_x","accel_y","accel_z","rpm"] if k not in out]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing) + ". Required: timestamp, accel_x, accel_y, accel_z, rpm, temperature")
    result=pd.DataFrame()
    for k,c in out.items(): result[k]=df[c]
    if "timestamp" not in result: result["timestamp"]=np.arange(len(df))/FS
    else:
        parsed=pd.to_datetime(result["timestamp"],errors="coerce")
        if parsed.notna().mean() > 0.8: result["timestamp"]=parsed
        else: result["timestamp"]=pd.to_numeric(result["timestamp"],errors="coerce")
    if "temperature" not in result: result["temperature"]=25.0
    for c in ["accel_x","accel_y","accel_z","rpm","temperature"]:
        result[c]=pd.to_numeric(result[c],errors="coerce")
    result=result.dropna(subset=["accel_x","accel_y","accel_z","rpm"]).reset_index(drop=True)
    return result


def analyze_csv(df):
    n=min(len(df),4000)
    if len(df)>n: df=df.tail(n).copy()
    if len(df)<100: raise ValueError("Upload at least 100 samples for meaningful analysis.")
    rpm=float(df.rpm.median()); temp=float(df.temperature.mean())
    x=df.accel_x.to_numpy(float); y=df.accel_y.to_numpy(float); z=df.accel_z.to_numpy(float)
    f=extract_features_xyz(x,y,z,rpm,temp)
    model_pred,conf,probs=predict(model,f)
    pred,decision_basis=reconcile_prediction(model_pred,f,conf)
    analysis=analyze_result(f,pred,conf,temp)
    analysis["model_prediction"]=model_pred
    analysis["decision_basis"]=decision_basis
    return df,f,pred,conf,probs,analysis


def demo_case(fault_type,rpm,seed=7):
    t,x,y,z,temp=create_demo_case(fault_type,rpm,seed)
    df=pd.DataFrame({"timestamp":t,"accel_x":x,"accel_y":y,"accel_z":z,"rpm":float(rpm),"temperature":temp,"label":fault_type})
    return analyze_csv(df)


def set_analysis(result, expected=None, source="Demo"):
    st.session_state.analysis=result
    st.session_state.expected_label=expected
    st.session_state.source=source


def metric_card(label,value,sub=""):
    return f'<div class="card"><div class="metric-label">{label}</div><div class="metric">{value}</div><div class="muted small">{sub}</div></div>'


def plot_base(fig,title,height=410):
    fig.update_layout(template="plotly_dark",height=height,title=title,margin=dict(l=45,r=20,t=58,b=45),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(4,13,19,.35)",font=dict(color="#dce8ee"),legend=dict(orientation="h",y=1.02,x=0))
    fig.update_xaxes(gridcolor="#1a313e",zerolinecolor="#1a313e")
    fig.update_yaxes(gridcolor="#1a313e",zerolinecolor="#1a313e")
    return fig


def diagnosis_name(pred, analysis):
    if pred.startswith("Bearing") and analysis.get("bearing_location"):
        return f"{pred} · {analysis['bearing_location']}"
    return pred


def render_conclusion(pred,f,conf,a,expected=None):
    name=diagnosis_name(pred,a)
    st.markdown(f'<div class="card"><div class="eyebrow">DIAGNOSTIC CONCLUSION</div><div class="big">{name}</div><div class="muted">Model probability: <b style="color:#ffb000">{conf*100:.1f}%</b> · Risk: <b>{a["severity"]}</b> · Diagnostic axis: <b>{f.get("diagnostic_axis","—")}</b></div></div>',unsafe_allow_html=True)
    if expected:
        ok = expected == pred
        st.markdown(f'<div class="action" style="border-left-color:{"#36d98b" if ok else "#ff5b5b"}"><b>Known-case validation:</b> expected <b>{expected}</b> · predicted <b>{pred}</b> · {"MATCH" if ok else "MISMATCH — inspect the evidence before trusting the model"}</div>',unsafe_allow_html=True)
    if a.get("model_prediction") and a.get("model_prediction") != pred:
        st.markdown(f'<div class="action"><b>AI + engineering cross-check:</b> Random Forest initially predicted <b>{a["model_prediction"]}</b>, but the decision layer selected <b>{pred}</b> because {a.get("decision_basis", "a stronger physical signature was detected")}.</div>',unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="action"><b>AI + engineering cross-check:</b> {a.get("decision_basis", "The ML prediction is consistent with the extracted vibration evidence.")}</div>',unsafe_allow_html=True)
    st.markdown("### Why this diagnosis?")
    for e in a["evidence"]:
        st.markdown(f'<div class="evidence">✓ {e}</div>',unsafe_allow_html=True)
    st.markdown(f'<div class="action"><b>Recommended inspection:</b> {a["recommendation"]}</div>',unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown('<div class="eyebrow">ROTATING MACHINERY INTELLIGENCE</div><div style="font-size:1.38rem;font-weight:900;margin:4px 0 12px">⚙ VibraGuard AI</div>',unsafe_allow_html=True)
page=st.sidebar.radio("Navigation",["Dashboard","Machine Registry","Machine Deterioration","Fault Prediction","Signal Analysis","Bearing Diagnosis","Feature Analysis","Trend & History","ML Performance","System Intelligence"])
st.sidebar.divider()
st.sidebar.markdown("**Demo machine**")
demo_fault=st.sidebar.selectbox("Choose a known condition",FAULT_TYPES,index=6)
demo_rpm=st.sidebar.slider("Demo RPM",1000,2800,1950,50)
if st.sidebar.button("▶ Run selected demo",use_container_width=True):
    set_analysis(demo_case(demo_fault,demo_rpm,seed=11),expected=demo_fault,source="Synthetic demo")
    st.rerun()
st.sidebar.caption("Demo signals are physics-informed synthetic waveforms. CSV analysis accepts 3-axis vibration + RPM + temperature.")

# Machine registry state
if "machines" not in st.session_state:
    st.session_state.machines = {
        "MACHINE-01": {"name":"Machine 01", "type":"Rotating Machine", "healthy":None, "inspections":[]},
        "MACHINE-02": {"name":"Machine 02", "type":"Rotating Machine", "healthy":None, "inspections":[]},
    }
if "selected_machine" not in st.session_state:
    st.session_state.selected_machine = "MACHINE-01"

def store_machine_csv(machine_id, file, kind):
    raw=pd.read_csv(file)
    clean=normalize_columns(raw)
    result=analyze_csv(clean)
    df,f,pred,conf,probs,a=result
    record={
        "name":getattr(file,"name","inspection.csv"),
        "timestamp":pd.Timestamp.now(),
        "samples":len(clean),
        "rms":float(f["resultant_rms"]),
        "kurtosis":float(f["resultant_kurtosis"]),
        "rpm":float(f["rpm"]),
        "temperature":float(f["temperature"]),
        "pred":pred, "conf":float(conf), "result":result, "features":f
    }
    if kind=="healthy":
        st.session_state.machines[machine_id]["healthy"]=record
    else:
        st.session_state.machines[machine_id]["inspections"].append(record)
    return record

def compare_to_healthy(machine, rec):
    h=machine.get("healthy")
    if not h: return None
    def pct(cur, base): return ((cur-base)/max(abs(base),1e-9))*100
    return {
        "rms_change":pct(rec["rms"],h["rms"]),
        "kurtosis_change":pct(rec["kurtosis"],h["kurtosis"]),
        "temp_change":rec["temperature"]-h["temperature"],
        "rpm_change":rec["rpm"]-h["rpm"]
    }

# Initial state
if "analysis" not in st.session_state:
    set_analysis(demo_case("Bearing - Inner Race",1950,seed=7),expected="Bearing - Inner Race",source="Synthetic demo")

# ============================================================
# MACHINE REGISTRY
# ============================================================
if page=="Machine Registry":
    st.markdown('<div class="eyebrow">MACHINE HEALTH PASSPORT</div><div class="vg-title">Machine Registry</div><div class="vg-sub">Each machine keeps its own healthy reference and an unlimited in-session inspection history.</div>',unsafe_allow_html=True)
    with st.form("register_machine"):
        c1,c2,c3=st.columns(3)
        mid=c1.text_input("Machine ID",value=f"MACHINE-{len(st.session_state.machines)+1:02d}")
        mname=c2.text_input("Machine name",value="Rotating Machine")
        mtype=c3.selectbox("Machine type",["Motor","Pump","Fan","Compressor","CNC Spindle","Other"])
        if st.form_submit_button("Register / Update Machine",type="primary"):
            st.session_state.machines[mid.strip()]={"name":mname.strip() or mid.strip(),"type":mtype,"healthy":None,"inspections":[]}
            st.session_state.selected_machine=mid.strip()
            st.success(f"Registered {mid.strip()}")
    st.markdown("### Registered machines")
    rows=[]
    for mid,m in st.session_state.machines.items():
        h=m.get("healthy"); ins=m.get("inspections",[])
        latest=ins[-1] if ins else h
        health="Healthy reference only" if h and not ins else ("Inspection history available" if ins else "No data")
        if h and latest:
            d=compare_to_healthy(m,latest)
            health=f"RMS {d['rms_change']:+.1f}% vs healthy" if d else health
        rows.append({"Machine ID":mid,"Name":m["name"],"Type":m["type"],"Healthy reference":"Yes" if h else "No","Inspections":len(ins),"Latest status":health})
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    st.info("Use Upload & Analyze to assign one healthy reference and as many current inspection CSV files as you want to each machine. Machine histories are kept separately in the running app session.")

# ============================================================
# DASHBOARD
# ============================================================
df,f,pred,conf,probs,a=st.session_state.analysis
expected=st.session_state.get("expected_label")

if page=="Dashboard":
    st.markdown('<div class="eyebrow">AI DOMAIN-X CHALLENGE 2026 · ROTATING MACHINERY</div><div class="vg-title">VibraGuard AI</div><div class="vg-sub">From 3-axis machine vibration to evidence-backed diagnosis, risk and inspection guidance.</div>',unsafe_allow_html=True)
    risk=a["severity"]; cls="danger" if risk=="HIGH" else "" if risk=="MEDIUM" else "ok"
    st.markdown(f'<div class="card {cls}"><div class="eyebrow">CURRENT MACHINE ASSESSMENT · {st.session_state.get("source","Analysis")}</div><div style="font-size:2rem;font-weight:900;margin:4px 0">{diagnosis_name(pred,a)}</div><div class="muted">Probability <b style="color:#ffb000">{conf*100:.1f}%</b> · Risk <b>{risk}</b> · {f["rpm"]:.0f} RPM · {f["temperature"]:.1f} °C · FFT axis <b>{f["diagnostic_axis"]}</b></div></div>',unsafe_allow_html=True)
    st.write("")
    cols=st.columns(5)
    vals=[("Resultant RMS",f["resultant_rms"],"overall 3-axis vibration"),("Kurtosis",f["resultant_kurtosis"],"impulsiveness"),("Dominant frequency",f["peak_frequency"],"Hz on diagnostic axis"),("1X amplitude",f["1x_amplitude"],f"rotation = {f['rpm']/60:.1f} Hz"),("Bearing indicator",a.get("bearing_frequency") or "—","only meaningful for bearing diagnosis")]
    for c,(lab,val,sub) in zip(cols,vals): c.markdown(metric_card(lab,f"{val:.3f}" if isinstance(val,float) else val,sub),unsafe_allow_html=True)
    render_conclusion(pred,f,conf,a,expected)
    st.markdown("### Signal snapshot")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=df.timestamp,y=df.accel_x,name="X",line=dict(color="#ffb000",width=1.4)))
    fig.add_trace(go.Scatter(x=df.timestamp,y=df.accel_y,name="Y",line=dict(color="#27d3e6",width=1.2)))
    fig.add_trace(go.Scatter(x=df.timestamp,y=df.accel_z,name="Z",line=dict(color="#9aabb5",width=1.2)))
    st.plotly_chart(plot_base(fig,"3-axis vibration — raw machine channels",340),use_container_width=True)

# ============================================================
# DEMO LAB
# ============================================================
elif page=="Demo Lab":
    st.markdown('<div class="eyebrow">KNOWN-CASE VALIDATION LAB</div><div class="vg-title">Test every fault scenario</div><div class="vg-sub">Choose a known synthetic condition, generate its 3-axis machine signal, and see whether the AI diagnosis agrees with the expected case.</div>',unsafe_allow_html=True)
    c1,c2=st.columns([1,1])
    with c1:
        default_fault = st.session_state.get("expected_label", FAULT_TYPES[0])
        if default_fault not in FAULT_TYPES:
            default_fault = FAULT_TYPES[0]
        selected=st.selectbox("Fault scenario", FAULT_TYPES, index=FAULT_TYPES.index(default_fault))
    with c2:
        rpm=st.number_input("Machine RPM",1000,2800,1950,50)
    if st.button("Run scenario",type="primary"):
        set_analysis(demo_case(selected,rpm,seed=21),expected=selected,source="Synthetic demo")
        st.rerun()
    df,f,pred,conf,probs,a=st.session_state.analysis
    expected=st.session_state.get("expected_label")
    render_conclusion(pred,f,conf,a,expected)
    st.markdown("### What the selected case should look like")
    evidence_map={
      "Healthy":"Stable vibration with low impulsiveness and no dominant fault pattern.",
      "Mechanical Imbalance":"A clear 1X rotational peak should dominate 2X and 3X.",
      "Misalignment":"2X and often 3X should be significant relative to 1X.",
      "Looseness":"Several higher harmonics should be visible rather than one clean 1X peak.",
      "Resonance":"A strong spectral response should appear around a structural/natural frequency rather than simply at 1X.",
      "Bearing - Outer Race":"Impacts plus envelope energy near BPFO.",
      "Bearing - Inner Race":"Impacts plus envelope energy near BPFI.",
      "Bearing - Rolling Element":"Impacts plus envelope energy near BSF.",
      "Bearing - Cage":"Impacts plus envelope energy near FTF.",
    }
    st.info(evidence_map[expected] if expected else "Select a scenario and run it.")
    st.markdown("### Quick check")
    st.dataframe(pd.DataFrame({"Expected": [expected], "Predicted": [pred], "Probability": [f"{conf*100:.1f}%"], "Result": ["MATCH" if expected==pred else "CHECK"]}),use_container_width=True,hide_index=True)

# ============================================================
# UPLOAD
# ============================================================
elif page=="Machine Deterioration":
    st.markdown('<div class="eyebrow">MACHINE HEALTH PASSPORT</div><div class="vg-title">Machine Deterioration</div><div class="vg-sub">Use this workflow only for machine-specific health tracking: establish a healthy fingerprint, then upload as many inspections as needed.</div>',unsafe_allow_html=True)

    machine_ids=list(st.session_state.machines.keys())
    selected=st.selectbox("Select machine",machine_ids,index=machine_ids.index(st.session_state.selected_machine) if st.session_state.selected_machine in machine_ids else 0)
    st.session_state.selected_machine=selected
    machine=st.session_state.machines[selected]

    c1,c2,c3,c4=st.columns(4)
    c1.metric("Machine",selected)
    c2.metric("Healthy reference","Loaded" if machine.get("healthy") else "Not loaded")
    c3.metric("Inspections",len(machine.get("inspections",[])))
    latest=machine.get("inspections",[])[-1] if machine.get("inspections") else None
    if machine.get("healthy") and latest:
        d=compare_to_healthy(machine,latest)
        status="Worsening" if d["rms_change"]>10 else "Stable"
        c4.metric("Latest status",status,f"{d['rms_change']:+.1f}% RMS vs healthy")
    else:
        c4.metric("Latest status","Awaiting data")

    st.markdown("### A. Healthy machine baseline")
    healthy=st.file_uploader("Upload the known-healthy CSV for this machine",type=["csv"],key=f"healthy_{selected}")
    if healthy and st.button("Save / Replace Healthy Reference",type="primary"):
        try:
            rec=store_machine_csv(selected,healthy,"healthy")
            st.success(f"Healthy reference saved for {selected}: {rec['samples']:,} samples.")
        except Exception as e:
            st.error(str(e))

    st.markdown("### B. Inspection history")
    inspections=st.file_uploader(
        "Upload one or many inspection CSV files",
        type=["csv"], accept_multiple_files=True, key=f"inspections_{selected}",
        help="Every uploaded file becomes a separate inspection belonging only to the selected machine."
    )
    if inspections and st.button("Add Inspection(s) to Machine Passport",type="primary"):
        added=0
        for file in inspections:
            try:
                store_machine_csv(selected,file,"inspection")
                added+=1
            except Exception as e:
                st.warning(f"Skipped {file.name}: {e}")
        st.success(f"Added {added} inspection(s) to {selected}.")

    h=machine.get("healthy"); ins=machine.get("inspections",[])
    if not h:
        st.info("Upload the healthy reference first.")
    elif not ins:
        st.info("Upload one or more inspection CSVs. Fault prediction remains available separately in the Fault Prediction tab.")
    else:
        st.markdown("### Healthy vs inspection evidence")
        rows=[]
        feature_keys=[
            ("resultant_rms","Resultant RMS","overall vibration severity","%"),
            ("resultant_kurtosis","Resultant Kurtosis","impulsiveness","%"),
            ("x_rms","X RMS","X-axis vibration","%"),
            ("y_rms","Y RMS","Y-axis vibration","%"),
            ("z_rms","Z RMS","Z-axis vibration","%"),
            ("crest_factor","Crest Factor","peak/RMS severity","%"),
            ("1x_amplitude","1X amplitude","rotational component","%"),
            ("2x_amplitude","2X amplitude","second harmonic","%"),
            ("3x_amplitude","3X amplitude","third harmonic","%"),
            ("bpfo_ratio","BPFO ratio","outer-race envelope evidence","%"),
            ("bpfi_ratio","BPFI ratio","inner-race envelope evidence","%"),
            ("bsf_ratio","BSF ratio","rolling-element envelope evidence","%"),
            ("ftf_ratio","FTF ratio","cage envelope evidence","%"),
        ]
        for r in ins:
            cf = r.get("features", {})
            hf = h.get("features", {})
            row={"Inspection":r["name"],"Time":r["timestamp"].strftime("%Y-%m-%d %H:%M:%S")}
            for key,label,_,_ in feature_keys:
                current=cf.get(key,np.nan)
                healthy_value=hf.get(key,0)
                row[label]=current
                row[label+" Δ%"]=((current-healthy_value)/max(abs(healthy_value),1e-9))*100 if pd.notna(current) else np.nan
            row["RPM"]=cf.get("rpm", r.get("rpm", 0))
            row["Temperature °C"]=cf.get("temperature", r.get("temperature", 0))
            row["Diagnosis"]=r.get("pred", "Unknown")
            rows.append(row)
        view=pd.DataFrame(rows)
        st.dataframe(view,use_container_width=True,hide_index=True)

        latest=ins[-1]
        d=compare_to_healthy(machine,latest)
        st.markdown(f'<div class="action"><b>Latest machine observation:</b> {latest["name"]} has Resultant RMS <b>{d["rms_change"]:+.1f}%</b> vs its healthy fingerprint, kurtosis <b>{d["kurtosis_change"]:+.1f}%</b>, temperature change <b>{d["temp_change"]:+.1f} °C</b>, and RPM change <b>{d["rpm_change"]:+.1f}%</b>. This is a deterioration indicator, not a fault diagnosis by itself.</div>',unsafe_allow_html=True)

        st.markdown("### Deterioration trends")
        trend_rows=[]
        for r in ins:
            cf = r.get("features", {})
            trend_rows.append({
                "timestamp":r["timestamp"], "RMS":cf.get("resultant_rms", 0), "Kurtosis":cf.get("resultant_kurtosis", 0),
                "X RMS":cf.get("x_rms", 0), "Y RMS":cf.get("y_rms", 0), "Z RMS":cf.get("z_rms", 0),
                "1X":cf.get("1x_amplitude", 0), "2X":cf.get("2x_amplitude", 0), "3X":cf.get("3x_amplitude", 0),
                "BPFO":cf.get("bpfo_ratio", 0), "BPFI":cf.get("bpfi_ratio", 0), "BSF":cf.get("bsf_ratio", 0), "FTF":cf.get("ftf_ratio", 0),
                "Temperature":cf.get("temperature", r.get("temperature", 0)), "RPM":cf.get("rpm", r.get("rpm", 0))
            })
        trend_df=pd.DataFrame(trend_rows).sort_values("timestamp")
        metric=st.selectbox("Trend feature",["RMS","Kurtosis","X RMS","Y RMS","Z RMS","1X","2X","3X","BPFO","BPFI","BSF","FTF","Temperature","RPM"])
        fig=go.Figure(go.Scatter(x=trend_df["timestamp"],y=trend_df[metric],mode="lines+markers",name=metric,line=dict(color="#ffb000",width=2.5)))
        st.plotly_chart(plot_base(fig,f"{metric} across machine inspections",390),use_container_width=True)

        # Explicit chronological RMS deterioration summary
        if len(trend_df)>=2:
            first=float(trend_df["RMS"].iloc[0]); last=float(trend_df["RMS"].iloc[-1])
            change=(last-first)/max(abs(first),1e-9)*100
            direction="worsening" if change>10 else "improving" if change<-10 else "broadly stable"
            st.markdown(f'<div class="evidence"><b>Time-based conclusion:</b> RMS changed from {first:.3f} to {last:.3f} ({change:+.1f}%) across stored inspections. The observed vibration trend is <b>{direction}</b>. Interpret this alongside RPM, temperature and diagnostic features.</div>',unsafe_allow_html=True)

        st.markdown("### Latest inspection")
        latest_index=len(ins)-1
        chosen=st.selectbox("Select stored inspection to analyze",range(len(ins)),index=latest_index,format_func=lambda i: ins[i]["name"])
        if st.button("Open selected inspection for full analysis"):
            rec=ins[chosen]
            set_analysis(rec["result"],expected=None,source=f"{selected} · {rec['name']}")
            st.success("Inspection loaded into the full Signal Analysis / Bearing Diagnosis / Feature Analysis / ML Performance pages.")
            st.rerun()

# ============================================================
# FAULT PREDICTION
# ============================================================
elif page=="Fault Prediction":
    st.markdown('<div class="eyebrow">INDEPENDENT FAULT DIAGNOSIS</div><div class="vg-title">Fault Prediction</div><div class="vg-sub">Upload a CSV when you want an immediate diagnosis. This workflow is intentionally independent of the Machine Passport.</div>',unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="eyebrow">QUICK CSV DIAGNOSIS</div><div class="big">Upload → Analyze → Diagnose</div><div class="muted">Use this for a one-off machine recording. It does not require machine registration or a healthy reference.</div></div>',unsafe_allow_html=True)
    fault_file=st.file_uploader("Upload vibration CSV for fault prediction",type=["csv"],accept_multiple_files=False,key="fault_prediction_csv")
    if fault_file:
        try:
            raw=pd.read_csv(fault_file)
            clean=normalize_columns(raw)
            result=analyze_csv(clean)
            if st.button("Predict Fault",type="primary"):
                set_analysis(result,expected=None,source=f"Direct CSV · {fault_file.name}")
                st.rerun()
            st.markdown(f'<div class="action"><b>Loaded:</b> {fault_file.name} · {len(clean):,} valid samples · {clean.rpm.median():.0f} RPM</div>',unsafe_allow_html=True)
        except Exception as e:
            st.error(str(e))

    st.markdown("### Existing Machine Passport inspections")
    mids=list(st.session_state.machines.keys())
    msel=st.selectbox("Select machine",mids,key="fault_machine_select")
    records=st.session_state.machines[msel].get("inspections",[])
    if records:
        idx=st.selectbox("Select stored inspection",range(len(records)),index=len(records)-1,format_func=lambda i: records[i]["name"],key="fault_inspection_select")
        if st.button("Predict Selected Machine Inspection",type="secondary"):
            rec=records[idx]
            set_analysis(rec["result"],expected=None,source=f"{msel} · {rec['name']}")
            st.rerun()
    else:
        st.caption("No stored inspections for this machine yet. Add them in Machine Deterioration.")

# ============================================================
# SIGNAL ANALYSIS
# ============================================================
elif page=="Signal Analysis":
    st.markdown('<div class="eyebrow">SIGNAL + FREQUENCY ANALYSIS</div><div class="vg-title">What the spectrum is telling us</div><div class="vg-sub">The FFT is calculated from a signed acceleration axis so rotational harmonics remain physically meaningful. The resultant is retained for overall vibration severity.</div>',unsafe_allow_html=True)
    df,f,pred,conf,probs,a=st.session_state.analysis
    st.markdown(f'<div class="action"><b>Diagnostic axis:</b> {f["diagnostic_axis"]} has the highest RMS and is used for FFT/1X/2X/3X analysis. <b>Resultant RMS:</b> {f["resultant_rms"]:.3f} is used for overall 3-axis severity.</div>',unsafe_allow_html=True)
    fig=go.Figure(); fig.add_trace(go.Scatter(x=df.timestamp,y=df["accel_"+f["diagnostic_axis"].lower()],name=f["diagnostic_axis"]+" axis",line=dict(color="#ffb000",width=1.5)))
    st.plotly_chart(plot_base(fig,"Diagnostic-axis time waveform",330),use_container_width=True)
    freq=f["fft_frequencies"]; spec=f["fft_spectrum"]; fr=f["rpm"]/60
    fig=go.Figure(); fig.add_trace(go.Scatter(x=freq,y=spec,name="FFT",line=dict(color="#27d3e6",width=2)))
    for label,val in [("1X",fr),("2X",2*fr),("3X",3*fr)]:
        fig.add_vline(x=val,line_dash="dot",line_color="#ffb000",annotation_text=f"{label} {val:.1f} Hz")
    fig.update_xaxes(range=[0,min(300,FS/2)])
    st.plotly_chart(plot_base(fig,"FFT spectrum with rotational markers",440),use_container_width=True)
    if pred=="Mechanical Imbalance":
        st.markdown(f'<div class="evidence"><b>FFT takeaway:</b> for imbalance, the useful signature is a dominant 1X peak at approximately {fr:.1f} Hz. The current analysis measures 1X={f["1x_amplitude"]:.3f} versus 2X={f["2x_amplitude"]:.3f}.</div>',unsafe_allow_html=True)
    elif pred=="Misalignment":
        st.markdown(f'<div class="evidence"><b>FFT takeaway:</b> misalignment is supported when 2X/3X become significant relative to 1X. Current values: 1X={f["1x_amplitude"]:.3f}, 2X={f["2x_amplitude"]:.3f}, 3X={f["3x_amplitude"]:.3f}.</div>',unsafe_allow_html=True)
    elif pred=="Resonance":
        msg = f"<div class='evidence'><b>FFT takeaway:</b> the dominant response is {f['peak_frequency']:.1f} Hz, so compare this frequency with the machine's known structural/natural frequencies rather than treating every peak as a fault.</div>"
        st.markdown(msg,unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="evidence"><b>FFT takeaway:</b> dominant peak = {f["peak_frequency"]:.1f} Hz; rotational frequency = {fr:.1f} Hz. The difference helps distinguish rotational harmonics from other spectral content.</div>',unsafe_allow_html=True)

# ============================================================
# BEARING
# ============================================================
elif page=="Bearing Diagnosis":
    st.markdown('<div class="eyebrow">BEARING-SPECIFIC DIAGNOSTICS</div><div class="vg-title">Outer race · Inner race · Rolling element · Cage</div><div class="vg-sub">BPFO, BPFI, BSF and FTF are RPM- and geometry-dependent reference frequencies, not fixed labels.</div>',unsafe_allow_html=True)
    df,f,pred,conf,probs,a=st.session_state.analysis
    bpfo,bpfi,bsf,ftf=bearing_frequencies(f["rpm"])
    names=[("BPFO","Outer Race",bpfo,f["bpfo_ratio"]),("BPFI","Inner Race",bpfi,f["bpfi_ratio"]),("BSF","Rolling Element",bsf,f["bsf_ratio"]),("FTF","Cage",ftf,f["ftf_ratio"])]
    cols=st.columns(4)
    for col,(key,loc,hz,ratio) in zip(cols,names): col.metric(f"{key} · {loc}",f"{hz:.2f} Hz",f"{ratio:.1f}× envelope baseline")
    if pred.startswith("Bearing"):
        expected_key=BEARING_MAP[pred]
        key,loc,ratio,ratios=bearing_diagnosis(f, preferred_key=expected_key)
        display_loc=loc if loc!="No strong bearing signature" else {"BPFO":"Unconfirmed","BPFI":"Unconfirmed","BSF":"Unconfirmed","FTF":"Unconfirmed"}[expected_key]
        match=key==expected_key
        st.markdown(f'<div class="card {"ok" if match else "danger"}"><div class="eyebrow">BEARING DIAGNOSIS</div><div class="big">{display_loc} · {expected_key}</div><div class="muted">AI class: {pred} · strongest measured indicator: {key or "none above threshold"} · probability: {conf*100:.1f}%</div></div>',unsafe_allow_html=True)
        st.markdown(f'<div class="action"><b>Evidence interpretation:</b> {"The predicted bearing component agrees with the strongest RPM-adjusted envelope indicator." if match else "The AI class and strongest envelope indicator disagree; treat this as an uncertain bearing diagnosis and inspect the evidence."}</div>',unsafe_allow_html=True)
    else:
        st.markdown('<div class="action"><b>Bearing localization not applied:</b> the current diagnosis is not a bearing class. BPFO/BPFI/BSF/FTF are shown as reference markers, but a noisy strongest marker is not treated as a bearing fault by itself.</div>',unsafe_allow_html=True)
    ef=f["envelope_frequencies"]; es=f["envelope_spectrum"]
    fig=go.Figure(); fig.add_trace(go.Scatter(x=ef,y=es,name="Envelope",line=dict(color="#27d3e6",width=2)))
    for key,val in [("BPFO",bpfo),("BPFI",bpfi),("BSF",bsf),("FTF",ftf)]: fig.add_vline(x=val,line_dash="dot",line_color="#ffb000",annotation_text=key)
    fig.update_xaxes(range=[0,min(220,FS/2)])
    st.plotly_chart(plot_base(fig,"Bearing envelope spectrum — RPM-adjusted markers",440),use_container_width=True)
    st.markdown("### Bearing reference table")
    st.dataframe(pd.DataFrame({"Indicator":[n[0] for n in names],"Component":[n[1] for n in names],"Calculated frequency (Hz)":[n[2] for n in names],"Envelope evidence (× baseline)":[n[3] for n in names]}),use_container_width=True,hide_index=True)
    st.caption("Prototype bearing geometry: 8 rolling elements, 10 mm ball diameter, 50 mm pitch diameter, 0° contact angle. Use actual bearing geometry for real diagnosis.")

# ============================================================
# FEATURES
# ============================================================
elif page=="Feature Analysis":
    st.markdown('<div class="eyebrow">FEATURE ENGINE</div><div class="vg-title">What the AI sees</div><div class="vg-sub">Each feature has a physical interpretation; the model combines them rather than using a single threshold.</div>',unsafe_allow_html=True)
    df,f,pred,conf,probs,a=st.session_state.analysis
    feature_view={k:f[k] for k in FEATURE_COLUMNS}
    st.dataframe(pd.DataFrame([feature_view]).T.rename(columns={0:"Value"}),use_container_width=True)
    cards=[("Resultant RMS","Overall 3-axis vibration severity",f["resultant_rms"]),("Kurtosis","Impulsive / impact-like behaviour",f["resultant_kurtosis"]),("1X","Rotational component",f["1x_amplitude"]),("2X","Second harmonic",f["2x_amplitude"]),("3X","Third harmonic",f["3x_amplitude"]),("Crest factor","Peak relative to RMS",f["crest_factor"])]
    cols=st.columns(3)
    for c,(n,d,v) in zip(cols*2,cards): c.markdown(metric_card(n,f"{v:.3f}",d),unsafe_allow_html=True)
    st.markdown(f'<div class="action"><b>Interpretation:</b> FFT/harmonic features use the signed {f["diagnostic_axis"]} axis; severity features use all three axes. This avoids the common mistake where taking the magnitude resultant first can manufacture 2X energy.</div>',unsafe_allow_html=True)

# ============================================================
# TREND
# ============================================================
elif page=="Trend & History":
    st.markdown('<div class="eyebrow">TIME-AWARE MONITORING</div><div class="vg-title">Trend & History</div><div class="vg-sub">The timestamp is used directly to show how vibration, temperature and speed change through the recording.</div>',unsafe_allow_html=True)
    df,f,pred,conf,probs,a=st.session_state.analysis
    trend_df=df.copy()
    trend_df["rms"] = np.sqrt((trend_df.accel_x**2 + trend_df.accel_y**2 + trend_df.accel_z**2).rolling(200, min_periods=50).mean())
    trend_df=trend_df.dropna(subset=["rms"]).copy()
    if len(trend_df) > 300:
        idx=np.linspace(0,len(trend_df)-1,300).astype(int)
        trend_df=trend_df.iloc[idx]
    xaxis=trend_df["timestamp"]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=xaxis,y=trend_df.rms,name="Resultant RMS",mode="lines",line=dict(color="#ffb000",width=2.5)))
    st.plotly_chart(plot_base(fig,"Vibration severity over time",400),use_container_width=True)
    first=float(trend_df.rms.iloc[0]); last=float(trend_df.rms.iloc[-1]); change=((last-first)/max(abs(first),1e-9))*100
    trend="increased" if change>5 else "decreased" if change<-5 else "remained broadly stable"
    st.markdown(f'<div class="action"><b>What the trend tells us:</b> RMS {trend} from <b>{first:.3f}</b> to <b>{last:.3f}</b> ({change:+.1f}%). This is useful for deterioration monitoring, but changes should be interpreted alongside RPM and temperature.</div>',unsafe_allow_html=True)
    c=st.columns(4)
    c[0].metric("Start RMS",f"{first:.3f}")
    c[1].metric("End RMS",f"{last:.3f}")
    c[2].metric("Temperature",f"{trend_df.temperature.iloc[0]:.1f} → {trend_df.temperature.iloc[-1]:.1f} °C")
    c[3].metric("RPM",f"{trend_df.rpm.min():.0f}–{trend_df.rpm.max():.0f}")
    st.markdown("### Recent readings")
    view=trend_df[["timestamp","rpm","temperature","rms"]].tail(12).copy()
    view.columns=["Timestamp","RPM","Temperature (°C)","Resultant RMS"]
    st.dataframe(view,use_container_width=True,hide_index=True)

# ============================================================
# ML PERFORMANCE
# ============================================================
elif page=="ML Performance":
    st.markdown('<div class="eyebrow">MODEL VALIDATION</div><div class="vg-title">AI Performance</div><div class="vg-sub">Validation on 4,500 physics-informed synthetic recordings. These metrics demonstrate the MVP pipeline, not industrial accuracy.</div>',unsafe_allow_html=True)
    c=st.columns(4)
    for col,(name,key) in zip(c,[("Accuracy","accuracy"),("Macro Precision","precision"),("Macro Recall","recall"),("Macro F1","f1")]): col.metric(name,f"{metrics[key]*100:.1f}%")
    st.markdown(f'<div class="action"><b>Validation design:</b> 9 classes × 500 recordings · RPM 1000–2800 · variable severity/noise/temperature · 3-axis variation · held-out test = {len(split_info["y_test"]):,} recordings. Synthetic metrics must not be presented as real-world accuracy.</div>',unsafe_allow_html=True)
    left,right=st.columns([1.25,1])
    with left:
        fig=go.Figure(data=go.Heatmap(z=matrix,x=FAULT_TYPES,y=FAULT_TYPES,colorscale=[[0,"#0b1821"],[.5,"#805900"],[1,"#ffb000"]],text=matrix,texttemplate="%{text}",hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>")); st.plotly_chart(plot_base(fig,"Held-out confusion matrix",520),use_container_width=True)
    with right:
        top=importance.head(10).sort_values(); fig=go.Figure(go.Bar(x=top.values,y=top.index,orientation="h",marker_color="#27d3e6")); st.plotly_chart(plot_base(fig,"What the Random Forest learned",520),use_container_width=True)
    st.markdown("### Judge-facing takeaway")
    st.markdown('<div class="card"><div class="big">The model is not the entire diagnosis.</div><div class="muted">Random Forest produces a probability over fault classes. The engineering layer then checks rotational harmonics, bearing characteristic frequencies, impulsiveness, operating RPM and temperature to explain the result. This is why a graph can be referenced during the final diagnosis instead of showing a black-box label.</div></div>',unsafe_allow_html=True)

# ============================================================
# SYSTEM INTELLIGENCE
# ============================================================
elif page=="System Intelligence":
    st.markdown('<div class="eyebrow">VIBRAGUARD INTELLIGENCE ENGINE</div><div class="vg-title">How VibraGuard Thinks</div><div class="vg-sub">The system is deliberately built as engineering analytics + machine learning + decision support, not simply CSV → ML → label.</div>',unsafe_allow_html=True)
    stages=[
      ("01","READ","X / Y / Z · RPM · temperature · timestamp","Capture vibration in three directions and preserve operating context."),
      ("02","SEPARATE","Resultant for severity · signed axis for FFT","The resultant answers 'how much vibration?'; the signed axis answers 'where are the frequency components?'"),
      ("03","EXTRACT","RMS · kurtosis · crest · FFT · 1X/2X/3X","Convert the waveform into measurable indicators of severity, impacts and rotational behaviour."),
      ("04","LOCALIZE","Envelope · BPFO · BPFI · BSF · FTF","Calculate bearing frequencies from RPM + bearing geometry and compare envelope evidence."),
      ("05","LEARN","Random Forest multiclass model","Combine interacting features to estimate the most likely machine condition."),
      ("06","CROSS-CHECK","AI probability + engineering evidence","Do not treat a high probability or a single spectral peak as proof; compare multiple signals."),
      ("07","DECIDE","Risk · trend · inspection focus","Translate the evidence into a technician-readable conclusion and a safe next inspection step."),
    ]
    for num,title,detail,why in stages:
        st.markdown(f'<div class="card" style="margin:9px 0"><div style="display:flex;gap:18px;align-items:flex-start"><div style="font-size:1.3rem;font-weight:900;color:#ffb000;min-width:36px">{num}</div><div><div class="eyebrow">{title}</div><div class="big" style="font-size:1.05rem">{detail}</div><div class="muted" style="margin-top:5px">{why}</div></div></div></div>',unsafe_allow_html=True)
    st.markdown("### The diagnostic chain")
    st.markdown('<div class="card"><div style="font-size:1.12rem;font-weight:900;text-align:center">RAW DATA → SIGNAL PHYSICS → FEATURES → AI PROBABILITY → EVIDENCE CROSS-CHECK → RISK → INSPECTION ACTION</div><hr style="border-color:#203542"><div class="muted" style="text-align:center">The output is not merely “abnormal”. It is a probable condition, supported by measurable indicators, operating context and a recommended inspection focus.</div></div>',unsafe_allow_html=True)
    st.markdown("### Fault evidence map")
    evidence_df=pd.DataFrame({"Condition":["Healthy","Mechanical Imbalance","Misalignment","Looseness","Resonance","Bearing — Outer Race","Bearing — Inner Race","Bearing — Rolling Element","Bearing — Cage"],"Primary evidence":["Stable amplitude/spectrum","Dominant 1X","2X / 3X harmonics","Multiple harmonics","Strong response near natural frequency","BPFO + impacts","BPFI + impacts","BSF + impacts","FTF + impacts"],"Inspection focus":["Routine monitoring","Rotor balance","Shaft/coupling alignment","Mounting/fasteners","Stiffness/natural frequency","Outer race","Inner race","Rolling elements","Cage/retainer"]})
    st.dataframe(evidence_df,use_container_width=True,hide_index=True)
    st.markdown("### Why this is different")
    for title,text in [
        ("3-axis aware","X/Y/Z are preserved. Overall severity uses the resultant, while frequency diagnosis uses a signed physical axis so 1X/2X/3X remain interpretable."),
        ("RPM-aware bearing physics","BPFO/BPFI/BSF/FTF are recalculated from RPM and illustrative bearing geometry for every analysis."),
        ("Evidence before action","The UI tells the evaluator what the graph means, why the model reached its result and where maintenance should inspect."),
        ("Honest AI validation","Synthetic data is clearly labelled. No claim of certified industrial accuracy is made."),
    ]:
        st.markdown(f'<div class="evidence"><b>{title}</b><br><span class="muted">{text}</span></div>',unsafe_allow_html=True)

st.markdown('<div class="foot">VibraGuard AI · Hackathon MVP · Decision support only. Bearing geometry in this prototype is illustrative; verify against the actual machine bearing specification.</div>',unsafe_allow_html=True)
