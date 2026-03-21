from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np
import os

app = Flask(__name__)

model         = None
explainer     = None
team_stats_db = {}
db_lower_map  = {}

KNOWN_MAPS   = ['Ascent', 'Bind', 'Breeze', 'Fracture', 'Haven', 'Icebox', 'Split']
KNOWN_AGENTS = []

SB_COLS = ['T1_ACS', 'T1_ADR', 'T1_KAST', 'T1_KD', 'T1_FKFD',
           'T2_ACS', 'T2_ADR', 'T2_KAST', 'T2_KD', 'T2_FKFD']


def get_explainer():
    """Build SHAP explainer lazily on first prediction, not at startup."""
    global explainer
    if explainer is None and model is not None:
        try:
            import shap
            explainer = shap.TreeExplainer(model)
        except Exception as e:
            print(f"WARNING: Could not build SHAP explainer: {e}")
    return explainer


def load_and_prepare():
    global model, team_stats_db, db_lower_map, KNOWN_AGENTS

    # Load model
    if os.path.exists('model.pkl'):
        try:
            with open('model.pkl', 'rb') as f:
                data = pickle.load(f)
            model = data['model'] if isinstance(data, dict) else data
            print("SUCCESS: Model loaded.")
        except Exception as e:
            print(f"ERROR loading model: {e}")
    else:
        print("ERROR: 'model.pkl' not found.")

    # Derive agent list from model feature names
    # Agents in the model are lowercase (e.g. T1_Agent_astra, T1_Agent_kayo)
    if model is not None and hasattr(model, 'get_booster'):
        try:
            feature_names = model.get_booster().feature_names or []
            KNOWN_AGENTS = sorted(set(
                f.replace('T1_Agent_', '')
                for f in feature_names
                if f.startswith('T1_Agent_')
            ))
            print(f"SUCCESS: Extracted {len(KNOWN_AGENTS)} agents from model: {KNOWN_AGENTS}")
        except Exception as e:
            print(f"WARNING: Could not extract agents from model: {e}")

    # Fallback agent list (lowercase to match training data)
    if not KNOWN_AGENTS:
        KNOWN_AGENTS = sorted([
            'Unknown', 'astra', 'breach', 'brimstone', 'chamber', 'cypher',
            'fade', 'gekko', 'harbor', 'jett', 'kayo', 'killjoy', 'neon',
            'omen', 'pearl', 'phoenix', 'raze', 'reyna', 'sage', 'skye',
            'sova', 'viper', 'yoru'
        ])
        print(f"INFO: Using fallback agent list ({len(KNOWN_AGENTS)} agents).")

    # Load team stats from data.csv
    if os.path.exists('data.csv'):
        try:
            df = pd.read_csv('data.csv')
            stats = {}
            for _, row in df.iterrows():
                team = row['Team']
                stats[team] = {
                    'form':    float(row.get('T1_Form',  0.5)),
                    'overall': float(row.get('T1_Overall', 0.5)),
                    'T1_ACS':  float(row.get('T1_ACS',  0)),
                    'T1_ADR':  float(row.get('T1_ADR',  0)),
                    'T1_KAST': float(row.get('T1_KAST', 0)),
                    'T1_KD':   float(row.get('T1_KD',   1)),
                    'T1_FKFD': float(row.get('T1_FKFD', 0)),
                }
            team_stats_db = stats
            db_lower_map  = {k.lower(): k for k in stats.keys()}
            print(f"SUCCESS: Loaded stats for {len(stats)} teams.")
        except Exception as e:
            print(f"ERROR loading data.csv: {e}")
    else:
        print("ERROR: 'data.csv' not found.")


load_and_prepare()


@app.route('/', methods=['GET', 'POST'])
def index():
    ctx = {
        't1_echo': '', 't2_echo': '',
        't1_agent_echo': '', 't2_agent_echo': '',
        'map_text': KNOWN_MAPS[0],
        'known_agents': KNOWN_AGENTS,
        'known_maps':   KNOWN_MAPS,
    }

    if request.method == 'POST':
        t1_raw   = request.form.get('team1',    '').strip()
        t2_raw   = request.form.get('team2',    '').strip()
        map_name = request.form.get('map_name', KNOWN_MAPS[0])
        # Normalise agent to lowercase and replace / with nothing (kayo not kay/o)
        t1_agent = request.form.get('t1_agent', 'Unknown').lower().replace('/', '')
        t2_agent = request.form.get('t2_agent', 'Unknown').lower().replace('/', '')

        ctx.update({
            't1_echo': t1_raw, 't2_echo': t2_raw,
            'map_text': map_name,
            't1_agent_echo': t1_agent,
            't2_agent_echo': t2_agent,
        })

        if not model:
            return render_template("index.html",
                                   error_text="System Error: Model not loaded.", **ctx)

        t1_key = db_lower_map.get(t1_raw.lower())
        t2_key = db_lower_map.get(t2_raw.lower())

        if not t1_key or not t2_key:
            return render_template("index.html",
                                   error_text="Error: One or both teams not found.", **ctx)

        s1 = team_stats_db[t1_key]
        s2 = team_stats_db[t2_key]

        # Build feature vector (must match training order exactly)
        base_features     = [s1['form'], s2['form'], s1['overall'], s2['overall']]
        sb_features       = [s1['T1_ACS'], s1['T1_ADR'], s1['T1_KAST'], s1['T1_KD'], s1['T1_FKFD'],
                             s2['T1_ACS'], s2['T1_ADR'], s2['T1_KAST'], s2['T1_KD'], s2['T1_FKFD']]
        map_features      = [1 if m == map_name else 0 for m in KNOWN_MAPS]
        t1_agent_features = [1 if a == t1_agent else 0 for a in KNOWN_AGENTS]
        t2_agent_features = [1 if a == t2_agent else 0 for a in KNOWN_AGENTS]

        features = np.array([
            base_features + sb_features + map_features +
            t1_agent_features + t2_agent_features
        ])

        feature_names = (
            ['T1_Form', 'T2_Form', 'T1_Overall', 'T2_Overall'] +
            SB_COLS + KNOWN_MAPS +
            [f'T1_Agent_{a}' for a in KNOWN_AGENTS] +
            [f'T2_Agent_{a}' for a in KNOWN_AGENTS]
        )

        # Prediction
        try:
            prediction_idx = model.predict(features)[0]
            confidence     = model.predict_proba(features)[0][prediction_idx]
            winner         = t1_key.upper() if prediction_idx == 1 else t2_key.upper()
        except Exception as e:
            return render_template("index.html",
                                   error_text=f"Prediction error: {e}", **ctx)

        # SHAP explanation (built lazily on first use)
        explanation_list = []
        try:
            exp = get_explainer()
            if exp:
                shap_values  = exp.shap_values(features)
                current_shap = (shap_values[prediction_idx][0]
                                if isinstance(shap_values, list)
                                else shap_values[0])
                sorted_idx = np.argsort(np.abs(current_shap))[::-1]
                for i in sorted_idx:
                    if abs(current_shap[i]) > 0.01:
                        impact = "Positive" if current_shap[i] > 0 else "Negative"
                        explanation_list.append(f"• {feature_names[i]} ({impact} Impact)")
                if not explanation_list:
                    explanation_list.append("No dominant factor found.")
        except Exception as e:
            explanation_list.append(f"SHAP unavailable: {e}")

        ctx.update({
            'prediction_text': winner,
            'confidence_text': f"CONFIDENCE: {confidence*100:.1f}%",
            'explanation':     explanation_list,
        })

    return render_template("index.html", **ctx)


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)