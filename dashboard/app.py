import dash
from dash import dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import networkx as nx
from datetime import datetime
import sys
import os

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from config import VARIABLES, DASHBOARD, SHOCKS, CAUSAL_DISCOVERY
except ImportError:
    # Fallback dummy for independent testing
    VARIABLES = {
        "names": ["mat_temp", "mat_density", "mat_flow_rate", "robot_speed", "robot_torque", 
                  "weld_heat", "ambient_humidity", "vibration", "defect_rate", "throughput"],
        "node_assignments": [0, 0, 0, 1, 1, 1, -1, 2, 2, 2],
        "controllable": [0, 2, 3, 5, 6],
    }
    DASHBOARD = {"max_display_points": 200, "update_interval_ms": 1000}
    CAUSAL_DISCOVERY = {"prediction_error_threshold": 2.0}

# Define Data Store
class DashboardDataStore:
    def __init__(self, max_length=200):
        self.max_length = max_length
        self.sensor_history = []
        self.adjacency_history = []
        self.action_history = []
        self.reward_history = []
        self.prediction_error_history = []
        self.explanation_history = []
        self.shock_events = []
        self.current_timestep = 0
        self.system_status = "Normal"

    def add_step(self, sensor_data, adjacency, action, reward, prediction_error):
        self.sensor_history.append(sensor_data)
        self.adjacency_history.append(adjacency)
        self.action_history.append(action)
        self.reward_history.append(reward)
        self.prediction_error_history.append(prediction_error)
        
        if len(self.sensor_history) > self.max_length:
            self.sensor_history.pop(0)
            self.adjacency_history.pop(0)
            self.action_history.pop(0)
            self.reward_history.pop(0)
            self.prediction_error_history.pop(0)
            
        self.current_timestep += 1
        
        if self.prediction_error_history[-1] > CAUSAL_DISCOVERY.get("prediction_error_threshold", 2.0):
            if self.system_status == "Normal":
                self.system_status = "Shock Detected"
        else:
            if self.system_status == "Shock Detected":
                self.system_status = "Recovering"
            elif self.system_status == "Recovering" and self.current_timestep % 50 == 0:
                self.system_status = "Normal"

    def get_latest_data(self):
        return {
            "sensor": self.sensor_history,
            "adjacency": self.adjacency_history[-1] if self.adjacency_history else None,
            "action": self.action_history,
            "reward": self.reward_history,
            "prediction_error": self.prediction_error_history,
            "timestep": self.current_timestep
        }
        
    def add_explanation(self, explanation):
        self.explanation_history.insert(0, explanation)
        if len(self.explanation_history) > 100:
            self.explanation_history.pop()
            
    def add_shock_event(self, shock):
        self.shock_events.append(shock)


# Initialize global data store
data_store = DashboardDataStore(max_length=DASHBOARD.get("max_display_points", 200))

# Colors mapping
NODE_COLORS = {
    0: "#00e676",  # Processor = Green
    1: "#00b0ff",  # Assembly = Blue
    2: "#ff1744",  # Inspector = Red
    -1: "#9e9e9e"  # Exogenous = Gray
}

# Dash App Setup
app = dash.Dash(
    __name__, 
    external_stylesheets=[dbc.themes.DARKLY, "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap"],
)
app.title = "Causal Digital Twin Dashboard"

# Custom CSS Inject
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body {
                font-family: 'Inter', sans-serif;
                background-color: #0a0a0f;
                color: #e0e0e0;
                margin: 0;
                padding: 20px;
                overflow-x: hidden;
            }
            .glass-card {
                background: rgba(25, 25, 35, 0.4);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.05);
                border-radius: 16px;
                padding: 20px;
                margin-bottom: 20px;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            }
            .header-title {
                font-weight: 600;
                font-size: 28px;
                margin-bottom: 5px;
                background: -webkit-linear-gradient(45deg, #00b0ff, #00e676);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .header-subtitle {
                font-weight: 300;
                font-size: 16px;
                color: #aaa;
            }
            .feed-container {
                max-height: 250px;
                overflow-y: auto;
                padding-right: 10px;
            }
            .feed-card {
                background: rgba(30, 30, 45, 0.6);
                border-left: 4px solid #444;
                border-radius: 8px;
                padding: 15px;
                margin-bottom: 12px;
                transition: transform 0.2s ease-in-out;
            }
            .feed-card:hover {
                transform: translateX(5px);
                background: rgba(40, 40, 55, 0.8);
            }
            .badge-low { border-color: #00e676; }
            .badge-medium { border-color: #ffea00; }
            .badge-high { border-color: #ff9100; }
            .badge-critical { border-color: #ff1744; }
            
            .status-dot {
                height: 12px;
                width: 12px;
                border-radius: 50%;
                display: inline-block;
                margin-right: 10px;
            }
            .status-Normal { background-color: #00e676; box-shadow: 0 0 10px #00e676; }
            .status-Shock { 
                background-color: #ff1744; 
                box-shadow: 0 0 15px #ff1744;
                animation: pulse-red 1s infinite;
            }
            .status-Recovering { background-color: #ff9100; box-shadow: 0 0 10px #ff9100; }
            
            @keyframes pulse-red {
                0% { box-shadow: 0 0 0 0 rgba(255, 23, 68, 0.7); }
                70% { box-shadow: 0 0 0 10px rgba(255, 23, 68, 0); }
                100% { box-shadow: 0 0 0 0 rgba(255, 23, 68, 0); }
            }
            
            ::-webkit-scrollbar { width: 6px; }
            ::-webkit-scrollbar-track { background: rgba(0,0,0,0.1); }
            ::-webkit-scrollbar-thumb { background: #444; border-radius: 3px; }
            ::-webkit-scrollbar-thumb:hover { background: #666; }
            
            .dash-graph { border-radius: 12px; overflow: hidden; }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Layout
app.layout = dbc.Container([
    dcc.Interval(id='interval-update', interval=DASHBOARD.get("update_interval_ms", 1000), n_intervals=0),
    
    # Header
    dbc.Row([
        dbc.Col([
            html.Div("Causal Digital Twin — Self-Healing Manufacturing Monitor", className="header-title"),
            html.Div([
                html.Span(id="status-indicator", className="status-dot status-Normal"),
                html.Span(id="header-subtitle", className="header-subtitle")
            ])
        ])
    ], className="glass-card", style={"padding": "15px 30px"}),
    
    # Main Grid Layout
    dbc.Row([
        # Left Column (Panel 1 & Panel 3)
        dbc.Col([
            # Panel 1: Causal Graph Viewer
            dbc.Row([
                dbc.Col([
                    html.Div([
                        html.H5("Causal Graph Viewer", style={"color": "#fff", "marginBottom": "15px"}),
                        dcc.Graph(id="causal-graph", config={"displayModeBar": False}, className="dash-graph")
                    ], className="glass-card")
                ])
            ]),
            # Panel 3: RL Actions & Reward
            dbc.Row([
                dbc.Col([
                    html.Div([
                        html.H5("RL Actions & Reward", style={"color": "#fff", "marginBottom": "15px"}),
                        dcc.Graph(id="rl-chart", config={"displayModeBar": False}, className="dash-graph")
                    ], className="glass-card")
                ])
            ])
        ], md=6),
        
        # Right Column (Panel 2 & Panel 4)
        dbc.Col([
            # Panel 2: Sensor Time Series
            dbc.Row([
                dbc.Col([
                    html.Div([
                        html.H5("Sensor Time Series", style={"color": "#fff", "marginBottom": "15px"}),
                        dcc.Graph(id="sensor-chart", config={"displayModeBar": False}, className="dash-graph")
                    ], className="glass-card")
                ])
            ]),
            # Panel 4: Prediction Error Monitor
            dbc.Row([
                dbc.Col([
                    html.Div([
                        html.H5("Prediction Error Monitor", style={"color": "#fff", "marginBottom": "15px"}),
                        dcc.Graph(id="error-chart", config={"displayModeBar": False}, className="dash-graph")
                    ], className="glass-card")
                ])
            ])
        ], md=6)
    ]),
    
    # Bottom Row (Panel 5)
    dbc.Row([
        dbc.Col([
            html.Div([
                html.H5("LLM Explanation Feed", style={"color": "#fff", "marginBottom": "15px"}),
                html.Div(id="explanation-feed", className="feed-container")
            ], className="glass-card")
        ])
    ])
], fluid=True)

# Helper function for plot styling
def get_empty_fig(title="Waiting for data..."):
    fig = go.Figure()
    fig.add_annotation(text=title, showarrow=False, font=dict(color="#666", size=16))
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", 
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10)
    )
    return fig

def style_fig(fig):
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#aaa", family="Inter"),
        margin=dict(l=40, r=40, t=20, b=30),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

@app.callback(
    [Output("status-indicator", "className"),
     Output("header-subtitle", "children"),
     Output("causal-graph", "figure"),
     Output("sensor-chart", "figure"),
     Output("rl-chart", "figure"),
     Output("error-chart", "figure"),
     Output("explanation-feed", "children")],
    [Input("interval-update", "n_intervals")]
)
def update_dashboard(n):
    data = data_store.get_latest_data()
    status = data_store.system_status
    timestep = data["timestep"]
    
    status_class = "status-dot " + ("status-Shock" if "Shock" in status else f"status-{status}")
    subtitle = f"Timestep: {timestep} | System Status: {status}"
    
    if timestep == 0 or not data["sensor"]:
        return status_class, subtitle, get_empty_fig(), get_empty_fig(), get_empty_fig(), get_empty_fig(), html.Div("No explanations yet...", style={"color": "#666"})
    
    # 1. Causal Graph
    adj = data["adjacency"]
    fig_graph = go.Figure()
    if adj is not None:
        G = nx.DiGraph()
        n_vars = len(VARIABLES["names"])
        for i in range(n_vars):
            G.add_node(i, name=VARIABLES["names"][i], assign=VARIABLES["node_assignments"][i])
            
        for i in range(n_vars):
            for j in range(n_vars):
                if adj[i, j] > 0.1:  # Threshold
                    G.add_edge(i, j, weight=adj[i, j])
                    
        # Node positions
        pos = nx.spring_layout(G, seed=42)
        
        # Edges
        edge_x = []
        edge_y = []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
            # Simple arrow representation
            fig_graph.add_annotation(
                x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="rgba(255,255,255,0.4)"
            )
            
        fig_graph.add_trace(go.Scatter(
            x=edge_x, y=edge_y, line=dict(width=1, color="rgba(255,255,255,0.2)"),
            hoverinfo='none', mode='lines'
        ))
        
        # Nodes
        node_x = []
        node_y = []
        node_colors = []
        node_text = []
        for node in G.nodes():
            node_x.append(pos[node][0])
            node_y.append(pos[node][1])
            assign = G.nodes[node]['assign']
            node_colors.append(NODE_COLORS.get(assign, "#ffffff"))
            node_text.append(G.nodes[node]['name'])
            
        fig_graph.add_trace(go.Scatter(
            x=node_x, y=node_y, mode='markers+text',
            text=node_text, textposition="bottom center",
            marker=dict(size=25, color=node_colors, line=dict(width=2, color="#fff")),
            hoverinfo='text', textfont=dict(color="#fff", size=10)
        ))
        
        fig_graph.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
    else:
        fig_graph = get_empty_fig()
        
    # 2. Sensor Time Series
    sensors = np.array(data["sensor"]) # shape (T, num_vars)
    time_axis = list(range(max(0, timestep - len(sensors)), timestep))
    fig_sensor = go.Figure()
    for i, name in enumerate(VARIABLES["names"]):
        assign = VARIABLES["node_assignments"][i]
        fig_sensor.add_trace(go.Scatter(
            x=time_axis, y=sensors[:, i], mode='lines',
            name=name, line=dict(color=NODE_COLORS.get(assign, "#fff"), width=2)
        ))
    fig_sensor = style_fig(fig_sensor)
    
    # Add vertical lines for shocks
    for shock in data_store.shock_events:
        st = shock["timestep"]
        if st in time_axis:
            fig_sensor.add_vline(x=st, line_dash="dash", line_color="rgba(255,23,68,0.7)")
            fig_sensor.add_annotation(x=st, y=1, yref="paper", text=shock["name"], showarrow=False, font=dict(color="#ff1744"))
    
    # 3. RL Actions & Reward
    actions = np.array(data["action"]) # shape (T, num_controllable)
    rewards = data["reward"]
    
    fig_rl = make_subplots(specs=[[{"secondary_y": True}]])
    
    if len(actions.shape) == 2 and actions.shape[1] > 0:
        for i, ctrl_idx in enumerate(VARIABLES["controllable"]):
            name = VARIABLES["names"][ctrl_idx]
            assign = VARIABLES["node_assignments"][ctrl_idx]
            fig_rl.add_trace(go.Bar(
                x=time_axis, y=actions[:, i], name=f"Act: {name}",
                marker_color=NODE_COLORS.get(assign, "#fff"), opacity=0.7
            ), secondary_y=False)
            
    fig_rl.add_trace(go.Scatter(
        x=time_axis, y=rewards, name="Reward", mode="lines",
        line=dict(color="#ffea00", width=3)
    ), secondary_y=True)
    
    fig_rl = style_fig(fig_rl)
    fig_rl.update_layout(barmode='stack', hovermode="x unified")
    fig_rl.update_yaxes(title_text="Actions", secondary_y=False)
    fig_rl.update_yaxes(title_text="Cumulative Reward", secondary_y=True)
    
    # 4. Prediction Error Monitor
    errors = data["prediction_error"]
    fig_err = go.Figure()
    fig_err.add_trace(go.Scatter(
        x=time_axis, y=errors, mode='lines', name='Prediction Error',
        line=dict(color="#00b0ff", width=2)
    ))
    
    # Threshold line
    threshold = CAUSAL_DISCOVERY.get("prediction_error_threshold", 2.0)
    fig_err.add_hline(y=threshold, line_dash="dash", line_color="#ff1744")
    
    # Highlight spikes
    err_arr = np.array(errors)
    spike_idx = np.where(err_arr > threshold)[0]
    if len(spike_idx) > 0:
        fig_err.add_trace(go.Scatter(
            x=[time_axis[i] for i in spike_idx], y=[errors[i] for i in spike_idx],
            mode='markers', marker=dict(color="#ff1744", size=8), name="Spikes"
        ))
        
    fig_err = style_fig(fig_err)
    fig_err.update_layout(yaxis_title="Error (z-score)")
    
    # 5. LLM Explanation Feed
    feed_elements = []
    for exp in data_store.explanation_history:
        sev = exp.get("severity", "low").lower()
        badge_class = f"badge-{sev}"
        card = html.Div([
            html.Div([
                html.Span(exp.get("timestamp", "00:00:00"), style={"fontSize": "12px", "color": "#888", "marginRight": "10px"}),
                dbc.Badge(sev.upper(), color="transparent", className=f"border {badge_class}", style={"color": "#fff"})
            ], style={"marginBottom": "8px"}),
            html.Div(exp.get("text", ""), style={"fontSize": "14px", "lineHeight": "1.5"})
        ], className=f"feed-card {badge_class}")
        feed_elements.append(card)
        
    if not feed_elements:
        feed_elements = [html.Div("No explanations generated yet.", style={"color": "#666", "fontStyle": "italic"})]

    return status_class, subtitle, fig_graph, fig_sensor, fig_rl, fig_err, feed_elements

if __name__ == '__main__':
    # For testing the dashboard standalone
    import threading
    import time
    
    def simulate_data():
        time.sleep(2)
        for i in range(1000):
            sensor = np.random.normal(0, 1, 10)
            adj = np.zeros((10, 10))
            if i % 100 < 50:
                adj[0, 1] = 0.5
                adj[1, 8] = 0.8
            else:
                adj[0, 1] = 0.2
                adj[1, 8] = 0.9
                adj[5, 7] = 0.6
                
            action = np.random.uniform(-0.1, 0.1, 5)
            reward = np.sin(i / 10.0) * 10 + i * 0.1
            err = np.random.exponential(0.5)
            if i == 200:
                err = 5.0
                data_store.add_shock_event({"timestep": i, "name": "Simulated Shock"})
                data_store.add_explanation({
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "severity": "critical",
                    "text": "Detected anomalous increase in prediction error. Causal structure may have changed."
                })
                
            data_store.add_step(sensor, adj, action, reward, err)
            
            if i % 50 == 0:
                data_store.add_explanation({
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "severity": "low",
                    "text": f"System nominal at timestep {i}. Model performing routine updates."
                })
                
            time.sleep(0.2)
            
    threading.Thread(target=simulate_data, daemon=True).start()
    app.run_server(debug=True, port=DASHBOARD.get("port", 8050))
