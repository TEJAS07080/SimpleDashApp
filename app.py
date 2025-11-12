import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objs as go
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import threading
import queue
import time
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import random

# Initialize the Dash app
app = dash.Dash(__name__)

# Global data structures
data_queue = queue.Queue(maxsize=100)
streaming_data = []
le_genre = LabelEncoder()
le_country = LabelEncoder()

# Sample Netflix content types and genres
GENRES = ['Action', 'Comedy', 'Drama', 'Thriller', 'Horror', 'Romance', 'Sci-Fi', 'Documentary']
COUNTRIES = ['US', 'UK', 'India', 'Korea', 'Japan', 'Spain', 'France', 'Canada']
CONTENT_TYPES = ['Movie', 'TV Show']

# Initialize label encoders
le_genre.fit(GENRES)
le_country.fit(COUNTRIES)

# ============= ML MODEL SETUP =============
class ViewingTimePredictor:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self._train_model()
    
    def _train_model(self):
        """Train model with synthetic Netflix data"""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate training data
        genres_encoded = np.random.randint(0, len(GENRES), n_samples)
        countries_encoded = np.random.randint(0, len(COUNTRIES), n_samples)
        release_years = np.random.randint(2010, 2024, n_samples)
        ratings = np.random.uniform(5.0, 9.5, n_samples)
        
        # Target: viewing time (minutes) based on features
        viewing_time = (
            genres_encoded * 8 +
            ratings * 15 +
            (2024 - release_years) * 2 +
            countries_encoded * 3 +
            np.random.normal(0, 10, n_samples)
        )
        viewing_time = np.clip(viewing_time, 20, 180)  # 20-180 minutes
        
        X = np.column_stack([genres_encoded, countries_encoded, release_years, ratings])
        self.model.fit(X, viewing_time)
    
    def predict(self, genre, country, release_year, rating):
        """Predict viewing time for given features"""
        genre_enc = le_genre.transform([genre])[0]
        country_enc = le_country.transform([country])[0]
        X = np.array([[genre_enc, country_enc, release_year, rating]])
        return self.model.predict(X)[0]

# Initialize predictor
predictor = ViewingTimePredictor()

# ============= STREAMING SIMULATION =============
def generate_netflix_record():
    """Generate a single Netflix streaming record"""
    genre = random.choice(GENRES)
    country = random.choice(COUNTRIES)
    release_year = random.randint(2010, 2024)
    rating = round(random.uniform(5.0, 9.5), 1)
    content_type = random.choice(CONTENT_TYPES)
    
    # Predict viewing time using ML model
    predicted_time = predictor.predict(genre, country, release_year, rating)
    actual_time = predicted_time + random.uniform(-15, 15)  # Add some variance
    
    return {
        'timestamp': datetime.now(),
        'genre': genre,
        'country': country,
        'release_year': release_year,
        'rating': rating,
        'content_type': content_type,
        'predicted_viewing_time': round(predicted_time, 2),
        'actual_viewing_time': round(max(20, actual_time), 2),
        'user_id': f"User_{random.randint(1000, 9999)}"
    }

def kafka_simulator():
    """Simulate Kafka stream - runs in background thread"""
    while True:
        record = generate_netflix_record()
        try:
            data_queue.put(record, block=False)
        except queue.Full:
            data_queue.get()  # Remove oldest
            data_queue.put(record)
        time.sleep(1)  # Generate new record every second

# Start streaming thread
streaming_thread = threading.Thread(target=kafka_simulator, daemon=True)
streaming_thread.start()

# ============= DASH LAYOUT =============
app.layout = html.Div([
    html.Div([
        html.H1("Netflix Real-Time Streaming Analytics Dashboard", 
                style={'textAlign': 'center', 'color': '#E50914', 'marginBottom': 10}),
        html.H3("Live Data Stream with ML-Powered Viewing Time Prediction", 
                style={'textAlign': 'center', 'color': '#666', 'marginBottom': 30})
    ]),
    
    # Metrics Row
    html.Div([
        html.Div([
            html.H4("Total Streams"),
            html.H2(id='total-streams', children='0')
        ], className='metric-box'),
        html.Div([
            html.H4("Avg Viewing Time"),
            html.H2(id='avg-viewing-time', children='0 min')
        ], className='metric-box'),
        html.Div([
            html.H4("Prediction Accuracy"),
            html.H2(id='prediction-accuracy', children='0%')
        ], className='metric-box'),
        html.Div([
            html.H4("Active Users"),
            html.H2(id='active-users', children='0')
        ], className='metric-box'),
    ], style={'display': 'flex', 'justifyContent': 'space-around', 'marginBottom': 30}),
    
    # Charts Row 1
    html.Div([
        html.Div([
            dcc.Graph(id='live-stream-graph')
        ], style={'width': '48%', 'display': 'inline-block'}),
        html.Div([
            dcc.Graph(id='prediction-scatter')
        ], style={'width': '48%', 'display': 'inline-block', 'float': 'right'}),
    ]),
    
    # Charts Row 2
    html.Div([
        html.Div([
            dcc.Graph(id='genre-distribution')
        ], style={'width': '48%', 'display': 'inline-block'}),
        html.Div([
            dcc.Graph(id='country-heatmap')
        ], style={'width': '48%', 'display': 'inline-block', 'float': 'right'}),
    ]),
    
    # Recent Streams Table
    html.Div([
        html.H3("Recent Streams (Last 10)", style={'textAlign': 'center', 'marginTop': 30}),
        html.Div(id='recent-streams-table')
    ]),
    
    # Auto-update interval
    dcc.Interval(
        id='interval-component',
        interval=2000,  # Update every 2 seconds
        n_intervals=0
    )
], style={'padding': '20px', 'fontFamily': 'Arial, sans-serif'})

# ============= CALLBACKS =============
@app.callback(
    [Output('total-streams', 'children'),
     Output('avg-viewing-time', 'children'),
     Output('prediction-accuracy', 'children'),
     Output('active-users', 'children'),
     Output('live-stream-graph', 'figure'),
     Output('prediction-scatter', 'figure'),
     Output('genre-distribution', 'figure'),
     Output('country-heatmap', 'figure'),
     Output('recent-streams-table', 'children')],
    [Input('interval-component', 'n_intervals')]
)
def update_dashboard(n):
    # Fetch data from queue
    while not data_queue.empty():
        try:
            record = data_queue.get_nowait()
            streaming_data.append(record)
            # Keep only last 100 records
            if len(streaming_data) > 100:
                streaming_data.pop(0)
        except queue.Empty:
            break
    
    if not streaming_data:
        return '0', '0 min', '0%', '0', {}, {}, {}, {}, html.Div()
    
    df = pd.DataFrame(streaming_data)
    
    # Metrics
    total_streams = len(df)
    avg_viewing = round(df['actual_viewing_time'].mean(), 2)
    
    # Calculate prediction accuracy (MAPE)
    mape = 100 - (abs(df['actual_viewing_time'] - df['predicted_viewing_time']) / df['actual_viewing_time'] * 100).mean()
    prediction_accuracy = round(mape, 2)
    
    active_users = df['user_id'].nunique()
    
    # Chart 1: Time series of viewing times
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['actual_viewing_time'],
        mode='lines+markers',
        name='Actual',
        line=dict(color='#E50914', width=2)
    ))
    fig1.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['predicted_viewing_time'],
        mode='lines+markers',
        name='Predicted',
        line=dict(color='#564d4d', width=2, dash='dash')
    ))
    fig1.update_layout(
        title='Real-Time Viewing Time Stream',
        xaxis_title='Time',
        yaxis_title='Viewing Time (min)',
        hovermode='x unified',
        height=400
    )
    
    # Chart 2: Prediction vs Actual scatter
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=df['predicted_viewing_time'],
        y=df['actual_viewing_time'],
        mode='markers',
        marker=dict(
            size=8,
            color=df.index,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Stream #")
        ),
        text=df['genre'],
        hovertemplate='<b>%{text}</b><br>Predicted: %{x:.1f} min<br>Actual: %{y:.1f} min'
    ))
    fig2.add_trace(go.Scatter(
        x=[df['predicted_viewing_time'].min(), df['predicted_viewing_time'].max()],
        y=[df['predicted_viewing_time'].min(), df['predicted_viewing_time'].max()],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash')
    ))
    fig2.update_layout(
        title='ML Prediction Accuracy',
        xaxis_title='Predicted Viewing Time (min)',
        yaxis_title='Actual Viewing Time (min)',
        height=400
    )
    
    # Chart 3: Genre distribution
    genre_counts = df['genre'].value_counts()
    fig3 = go.Figure(data=[go.Bar(
        x=genre_counts.index,
        y=genre_counts.values,
        marker_color='#E50914'
    )])
    fig3.update_layout(
        title='Content Genre Distribution',
        xaxis_title='Genre',
        yaxis_title='Stream Count',
        height=400
    )
    
    # Chart 4: Country viewing patterns
    country_avg = df.groupby('country')['actual_viewing_time'].mean().round(2)
    fig4 = go.Figure(data=[go.Bar(
        x=country_avg.index,
        y=country_avg.values,
        marker_color='#564d4d'
    )])
    fig4.update_layout(
        title='Average Viewing Time by Country',
        xaxis_title='Country',
        yaxis_title='Avg Viewing Time (min)',
        height=400
    )
    
    # Recent streams table
    recent_df = df.tail(10)[::-1]
    table = html.Table([
        html.Thead(html.Tr([
            html.Th('User ID'),
            html.Th('Genre'),
            html.Th('Country'),
            html.Th('Rating'),
            html.Th('Predicted Time'),
            html.Th('Actual Time'),
            html.Th('Error')
        ])),
        html.Tbody([
            html.Tr([
                html.Td(row['user_id']),
                html.Td(row['genre']),
                html.Td(row['country']),
                html.Td(f"{row['rating']}⭐"),
                html.Td(f"{row['predicted_viewing_time']:.1f} min"),
                html.Td(f"{row['actual_viewing_time']:.1f} min"),
                html.Td(f"{abs(row['actual_viewing_time'] - row['predicted_viewing_time']):.1f} min",
                       style={'color': 'green' if abs(row['actual_viewing_time'] - row['predicted_viewing_time']) < 10 else 'orange'})
            ]) for _, row in recent_df.iterrows()
        ])
    ], style={'width': '100%', 'marginTop': '20px', 'borderCollapse': 'collapse'})
    
    return (
        str(total_streams),
        f"{avg_viewing} min",
        f"{prediction_accuracy}%",
        str(active_users),
        fig1, fig2, fig3, fig4, table
    )

# Add CSS styling
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            .metric-box {
                background: linear-gradient(135deg, #E50914 0%, #831010 100%);
                color: white;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                width: 22%;
            }
            .metric-box h4 {
                margin: 0;
                font-size: 14px;
                opacity: 0.9;
            }
            .metric-box h2 {
                margin: 10px 0 0 0;
                font-size: 32px;
            }
            table {
                border: 1px solid #ddd;
                font-size: 14px;
            }
            th {
                background-color: #E50914;
                color: white;
                padding: 12px;
                text-align: left;
            }
            td {
                padding: 10px;
                border-bottom: 1px solid #ddd;
            }
            tr:hover {
                background-color: #f5f5f5;
            }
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

if __name__ == '__main__':
    app.run(debug=True, port=8050)