import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Battery Life Prediction", layout="wide")

st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
        font-weight: bold;
        border: none;
        padding: 10px;
    }
    .stButton>button:hover { background-color: #45a049; }
    </style>
""", unsafe_allow_html=True)

st.markdown(
    "<h2 style='text-align:center;color:white;background-color:#2b5b9c;"
    "padding:20px;border-radius:5px;margin-bottom:20px;font-family:sans-serif;'>"
    "AI-Based Chatbot for Lithium-Ion Battery Life Prediction \U0001F50B<br>"
    "<span style='font-size:16px;font-weight:normal;color:#e0e0e0;'>"
    "Predicting the Remaining Useful Life of Lithium-Ion Batteries</span></h2>",
    unsafe_allow_html=True,
)

# ── Constants ────────────────────────────────────────────────────────────────
FEATURES = ['cycle', 'temperature_c', 'voltage_cutoff', 'resistance_ohm']
TARGET   = 'capacity_ah'
SEQ_LEN  = 10

# ── Session state defaults ───────────────────────────────────────────────────
for key, val in {
    'df': None, 'model_rf': None, 'model_lr': None, 'model_lstm': None,
    'scaler': None, 'lstm_ready': False,
    'training_done': False, 'messages': [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Helpers ──────────────────────────────────────────────────────────────────
def build_sequences(X_arr, y_arr, seq_len):
    Xs, ys = [], []
    for i in range(len(X_arr) - seq_len):
        Xs.append(X_arr[i: i + seq_len])
        ys.append(y_arr[i + seq_len])
    return np.array(Xs), np.array(ys)

# ── Sidebar: upload + async-style training ───────────────────────────────────
uploaded_file = st.sidebar.file_uploader("Upload synthetic CSV", type="csv")

if uploaded_file is not None and st.session_state.df is None:
    df = pd.read_csv(uploaded_file)
    st.session_state.df = df

    df_clean = df.dropna(subset=FEATURES + [TARGET]).copy()
    X_raw  = df_clean[FEATURES].values
    y_raw  = df_clean[TARGET].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    st.session_state.scaler = scaler

    # Training progress shown in sidebar — page layout is already rendered below
    with st.sidebar.status("Training models…", expanded=True) as status:
        # Random Forest (fast)
        st.write("⏳ Fitting Random Forest…")
        rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        rf.fit(X_raw, y_raw)
        st.session_state.model_rf = rf
        st.write("✅ Random Forest ready")

        # Linear Regression (extrapolates well for higher cycles)
        st.write("⏳ Fitting Linear Regression…")
        lr = LinearRegression()
        lr.fit(X_raw, y_raw)
        st.session_state.model_lr = lr
        st.write("✅ Linear Regression ready")

        # LSTM (slow — shown with explicit step)
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.callbacks import EarlyStopping

            st.write("⏳ Fitting LSTM (may take ~30 s)…")
            X_seq, y_seq = build_sequences(X_scaled, y_raw, SEQ_LEN)

            model_lstm = Sequential([
                LSTM(64, input_shape=(SEQ_LEN, len(FEATURES)), return_sequences=True),
                Dropout(0.2),
                LSTM(32),
                Dropout(0.2),
                Dense(1),
            ])
            model_lstm.compile(optimizer='adam', loss='mse')
            es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            model_lstm.fit(
                X_seq, y_seq,
                epochs=60, batch_size=32,
                validation_split=0.1,
                callbacks=[es],
                verbose=0,
            )
            st.session_state.model_lstm = model_lstm
            st.session_state.lstm_ready = True
            st.write("✅ LSTM ready")
        except ImportError:
            st.write("⚠️ TensorFlow not found — LSTM skipped")

        status.update(label="✅ Models trained!", state="complete", expanded=False)

    st.session_state.training_done = True

# ── Pull from session state ───────────────────────────────────────────────────
df         = st.session_state.df
model_rf   = st.session_state.model_rf
model_lr   = st.session_state.model_lr
model_lstm = st.session_state.model_lstm
scaler     = st.session_state.scaler
lstm_ready = st.session_state.lstm_ready

if df is None:
    st.info("Please upload the dataset CSV in the sidebar to start.")
    st.stop()

# ── TOP LAYOUT — always rendered ─────────────────────────────────────────────
top_col1, top_col2 = st.columns([1, 2], gap="large")

with top_col1:
    st.markdown("#### Input Parameters")
    cycle_in = st.number_input("Number of Charge Cycles",    min_value=0,   value=350,  step=10)
    temp_in  = st.number_input("Average Temperature (°C)",   min_value=0.0, value=32.5, step=0.5)
    volt_in  = st.number_input("Voltage Cutoff (V)",         min_value=2.0, max_value=3.0, value=2.5, step=0.01)
    res_in   = st.number_input("Internal Resistance (mΩ)",   min_value=0.0, value=45.0, step=1.0)

    algo_choice = st.selectbox("Prediction Algorithm", [
        "Linear Regression (Extrapolation)",
        "Ensemble (LR + RF + LSTM)",
        "Random Forest + LSTM (Ensemble)",
        "Random Forest (Tree-based)",
        "LSTM (Deep Learning)",
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    if model_rf is None:
        st.warning("Please upload the CSV first to train models.")
    else:
        res_ohm    = res_in / 1000.0
        input_data = pd.DataFrame({
            'cycle':          [cycle_in],
            'temperature_c':  [temp_in],
            'voltage_cutoff': [volt_in],
            'resistance_ohm': [res_ohm],
        })

        pred_rf = model_rf.predict(input_data)[0]
        pred_lr = model_lr.predict(input_data)[0] if model_lr is not None else pred_rf

        # LSTM: build sequence from tail of dataset + user row
        pred_lstm = None
        if lstm_ready and model_lstm is not None:
            df_clean  = df.dropna(subset=FEATURES + [TARGET])
            ref       = df_clean.tail(SEQ_LEN - 1)[FEATURES].values
            if len(ref) < SEQ_LEN - 1:
                pad = np.repeat(ref[:1], SEQ_LEN - 1 - len(ref), axis=0)
                ref = np.vstack([pad, ref])
            user_row   = np.array([[cycle_in, temp_in, volt_in, res_ohm]])
            seq_scaled = scaler.transform(np.vstack([ref, user_row]))
            pred_lstm  = float(model_lstm.predict(
                seq_scaled.reshape(1, SEQ_LEN, len(FEATURES)), verbose=0)[0][0])

        if "Ensemble (LR + RF + LSTM)" in algo_choice and pred_lstm is not None:
            pred_cap = (pred_lr + pred_rf + pred_lstm) / 3.0
            algo_used = "Ensemble (LR + RF + LSTM)"
        elif "Ensemble" in algo_choice and pred_lstm is not None:
            pred_cap = (pred_rf + pred_lstm) / 2.0
            algo_used = "Ensemble (RF + LSTM)"
        elif "LSTM" in algo_choice:
            if pred_lstm is not None:
                pred_cap  = pred_lstm
                algo_used = "LSTM"
            else:
                st.warning("LSTM not ready yet — using Linear Regression instead.")
                pred_cap  = pred_lr
                algo_used = "Linear Regression"
        elif "Linear Regression" in algo_choice:
            pred_cap  = pred_lr
            algo_used = "Linear Regression"
        else:
            pred_cap  = pred_rf
            algo_used = "Random Forest"

        st.session_state.pred_cap  = pred_cap
        st.session_state.cycle_in  = cycle_in
        st.session_state.algo_used = algo_used

# ── Chatbot — always rendered ────────────────────────────────────────────────
with top_col2:
    st.markdown("#### Chatbot Assistant")

    chat_container = st.container(height=350)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if prompt := st.chat_input("What is the remaining life of my battery?"):
        st.session_state.messages.append({"role": "user", "content": prompt})

        if "pred_cap" in st.session_state:
            max_cap    = df[TARGET].max()
            health_pct = min(100.0, (st.session_state.pred_cap / max_cap) * 100)
            eol_cap    = 0.7 * max_cap
            fade_rate  = df[TARGET].diff().abs().mean()
            cycles_left = (
                max(0, int((st.session_state.pred_cap - eol_cap) / fade_rate))
                if st.session_state.pred_cap > eol_cap else 0
            )
            algo = st.session_state.get("algo_used", "model")

            p_lower = prompt.lower()
            if "capacity" in p_lower:
                resp = f"The predicted current capacity is **{st.session_state.pred_cap:.2f} Ah** out of a maximum {max_cap:.2f} Ah."
            elif "health" in p_lower or "percentage" in p_lower:
                resp = f"The current battery health is predicted to be at **{health_pct:.1f}%**."
            elif "algorithm" in p_lower or "model" in p_lower:
                resp = f"I am currently using the **{algo}** model to make these predictions."
            elif "advice" in p_lower or "recommendation" in p_lower or "replace" in p_lower:
                if health_pct >= 80:
                    resp = "Your battery is in great condition! Keep using it normally. Try to avoid extreme temperatures."
                elif health_pct >= 60:
                    resp = "Your battery is showing normal wear. It's still good, but you might notice slightly reduced range."
                else:
                    resp = "Your battery health is poor and approaching end-of-life. Consider scheduling a replacement soon."
            elif "life" in p_lower or "cycles" in p_lower or "remaining" in p_lower:
                resp = (
                    f"Based on the **{algo}** prediction, your battery has approximately "
                    f"**{cycles_left} cycles** remaining.\n\n"
                    f"Battery health is currently at **{health_pct:.0f}%**."
                )
            else:
                resp = (
                    f"I'm not sure about that. But based on the **{algo}** prediction, your battery has "
                    f"approximately **{cycles_left} cycles** remaining (health at **{health_pct:.0f}%**).\n\n"
                    f"*Try asking me about 'capacity', 'health', 'algorithm', 'advice', or 'remaining life'.*"
                )
        else:
            resp = "Please make sure models are trained first."

        st.session_state.messages.append({"role": "assistant", "content": resp})
        st.rerun()

st.markdown("---")

# ── BOTTOM CHARTS ─────────────────────────────────────────────────────────────
bot_col1, bot_col2, bot_col3 = st.columns([1.5, 1, 1], gap="medium")

max_cap          = df[TARGET].max()
health_pct       = 100.0
cycles_remaining = 120
months_left      = 18

if 'pred_cap' in st.session_state:
    health_pct = min(100.0, (st.session_state.pred_cap / max_cap) * 100)
    eol_cap    = 0.7 * max_cap
    fade_rate  = df[TARGET].diff().abs().mean()
    cycles_remaining = (
        max(0, int((st.session_state.pred_cap - eol_cap) / fade_rate))
        if st.session_state.pred_cap > eol_cap else 0
    )
    months_left = max(0, int(cycles_remaining / 30))

with bot_col1:
    st.markdown("##### Capacity Degradation Over Cycles")
    sample_batt = df[df['battery_id'] == df['battery_id'].iloc[0]].copy()
    fig_deg = px.line(sample_batt, x='cycle', y=TARGET, color_discrete_sequence=['#e67e22'])
    fig_deg.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=250,
                          plot_bgcolor="#1e2130", paper_bgcolor="#1e2130")
    fig_deg.update_xaxes(title="Charge Cycles", showgrid=True, gridcolor="#2d3250", color="#ffffff")
    fig_deg.update_yaxes(title="Capacity (Ah)", showgrid=True, gridcolor="#2d3250", color="#ffffff")
    if 'pred_cap' in st.session_state:
        fig_deg.add_trace(go.Scatter(
            x=[st.session_state.cycle_in], y=[st.session_state.pred_cap],
            mode='markers',
            marker=dict(size=12, color='green', line=dict(width=2, color='white')),
            name='Current Status',
        ))
    st.plotly_chart(fig_deg, width='stretch')

with bot_col2:
    st.markdown("##### Battery Health Status")
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.markdown(
        f"<h3 style='color:#2E8B57;text-align:center;margin-bottom:0;'>"
        f"{cycles_remaining} <span style='font-size:16px;color:black;'>Cycles</span></h3>",
        unsafe_allow_html=True,
    )
    health_color = "#2E8B57" if health_pct >= 70 else "#FFA500" if health_pct >= 50 else "#DC143C"
    health_txt   = "Good"   if health_pct >= 70 else "Fair"    if health_pct >= 50 else "Poor"
    c2.markdown(
        f"<h3 style='color:{health_color};text-align:center;margin-bottom:0;'>"
        f"{health_pct:.1f}% <span style='font-size:16px;font-weight:normal;'>{health_txt}</span></h3>",
        unsafe_allow_html=True,
    )
    fig_donut = go.Figure(go.Pie(
        values=[health_pct, max(0, 100 - health_pct)],
        labels=['Health', 'Degraded'],
        hole=0.7,
        marker_colors=[health_color, '#f0f0f0'],
        textinfo='none',
    ))
    fig_donut.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0), height=180)
    st.plotly_chart(fig_donut, width='stretch')

with bot_col3:
    st.markdown("##### Projected Lifespan")
    st.markdown(f"<h4 style='color:#2b5b9c;'>Approx. {months_left} Months</h4>", unsafe_allow_html=True)
    temps     = ['25°C', '30°C', '35°C', '40°C']
    lifespans = [months_left + 15, months_left + 7, months_left, max(0, months_left - 10)]
    fig_bar   = px.bar(x=temps, y=lifespans, color_discrete_sequence=['#2b5b9c'])
    fig_bar.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=200,
                          plot_bgcolor="#1e2130", paper_bgcolor="#1e2130")
    fig_bar.update_xaxes(title="", showgrid=False, color="#ffffff")
    fig_bar.update_yaxes(title="Months", showgrid=True, gridcolor="#2d3250", color="#ffffff")
    st.plotly_chart(fig_bar, width='stretch')