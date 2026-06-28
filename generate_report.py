import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pathlib import Path

base = Path(__file__).resolve().parent
csv_path = base / 'Mall_Customers.csv'
out_path = base / 'results.html'

dataset = pd.read_csv(csv_path)
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = dataset[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

k = 5
kmeans = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=42)
dataset['Cluster'] = kmeans.fit_predict(X_scaled)

centroids = scaler.inverse_transform(kmeans.cluster_centers_)
centroids_df = pd.DataFrame(centroids, columns=features).round(2)
cluster_summary = (
    dataset.groupby('Cluster')
    .agg(Count=('Cluster', 'size'), Age=('Age', 'mean'), Income=('Annual Income (k$)', 'mean'), Spending=('Spending Score (1-100)', 'mean'))
    .round(2)
    .reset_index()
    .sort_values('Cluster')
)

max_wcss = max(wcss)
min_wcss = min(wcss)
points = []
for idx, val in enumerate(wcss):
    x = 40 + idx * 60
    y = 360 - ((val - min_wcss) / (max_wcss - min_wcss or 1)) * 300
    points.append(f'{x},{y}')
svg_points = ' '.join(points)

cluster_cards = ''.join(
    f'<div class="cluster-card"><h3>Cluster {int(row.Cluster)}</h3><span class="pill">{int(row.Count)} customers</span><ul><li>Average age: {row.Age:.1f}</li><li>Average income: {row.Income:.1f}k$</li><li>Average spending score: {row.Spending:.1f}</li></ul></div>'
    for _, row in cluster_summary.iterrows()
)

centroid_rows = ''.join(
    f'<tr><td>{i + 1}</td><td>{row[0]:.2f}</td><td>{row[1]:.2f}</td><td>{row[2]:.2f}</td></tr>'
    for i, row in centroids_df.iterrows()
)

html_out = f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Customer Segmentation Report</title>
  <style>
    :root {{ --bg: #07111f; --panel: #101b2d; --accent: #38bdf8; --accent-2: #8b5cf6; --text: #e5eefc; --muted: #8da5c6; --good: #34d399; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: linear-gradient(135deg, var(--bg), #15233c); color: var(--text); }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 32px 20px 48px; }}
    .hero {{ background: rgba(16, 27, 45, 0.95); border: 1px solid rgba(255,255,255,0.08); border-radius: 24px; padding: 28px 30px; box-shadow: 0 12px 35px rgba(0,0,0,.25); }}
    .hero h1 {{ margin: 0 0 10px; font-size: 2rem; }}
    .hero p {{ margin: 0; color: var(--muted); line-height: 1.6; }}
    .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-top: 24px; }}
    .card {{ background: linear-gradient(145deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03)); border: 1px solid rgba(255,255,255,0.07); border-radius: 18px; padding: 18px 20px; }}
    .card h3 {{ margin: 0 0 8px; font-size: 0.92rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }}
    .card .value {{ font-size: 1.55rem; font-weight: 700; }}
    section {{ margin-top: 24px; }}
    .panel {{ background: rgba(16, 27, 45, 0.95); border: 1px solid rgba(255,255,255,0.08); border-radius: 22px; padding: 22px 24px; }}
    .panel h2 {{ margin-top: 0; margin-bottom: 16px; font-size: 1.2rem; }}
    .chart-box {{ background: #0d1626; border-radius: 16px; padding: 16px; }}
    svg {{ width: 100%; height: 400px; }}
    .cluster-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }}
    .cluster-card {{ background: linear-gradient(145deg, rgba(56, 189, 248, 0.13), rgba(139, 92, 246, 0.1)); border: 1px solid rgba(255,255,255,0.08); border-radius: 16px; padding: 16px; }}
    .cluster-card h3 {{ margin: 0 0 10px; }}
    .cluster-card ul {{ padding-left: 18px; color: var(--muted); line-height: 1.7; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid rgba(255,255,255,0.08); }}
    th {{ color: var(--muted); font-weight: 600; }}
    .pill {{ display: inline-block; padding: 6px 10px; border-radius: 999px; background: rgba(52, 211, 153, 0.18); color: var(--good); font-size: 0.9rem; }}
    @media (max-width: 700px) {{ .wrap {{ padding: 20px 12px 36px; }} .hero {{ padding: 20px; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>Customer Segmentation Report</h1>
      <p>This page summarizes the K-means clustering results for the mall customer dataset using Age, Annual Income, and Spending Score.</p>
      <div class="stats">
        <div class="card"><h3>Customers</h3><div class="value">{len(dataset)}</div></div>
        <div class="card"><h3>Clusters</h3><div class="value">{k}</div></div>
        <div class="card"><h3>Best Count</h3><div class="value">{k}</div></div>
        <div class="card"><h3>Elbow Value</h3><div class="value">{wcss[k-1]:.1f}</div></div>
      </div>
    </div>

    <section>
      <div class="panel">
        <h2>Elbow Method Curve</h2>
        <div class="chart-box">
          <svg viewBox="0 0 620 400" role="img" aria-label="Elbow method chart">
            <line x1="30" y1="360" x2="590" y2="360" stroke="#3b4b63" stroke-width="2" />
            <line x1="30" y1="40" x2="30" y2="360" stroke="#3b4b63" stroke-width="2" />
            <polyline fill="none" stroke="#38bdf8" stroke-width="4" points="{svg_points}" />
            <g fill="#e5eefc" font-size="13" font-family="Segoe UI">
              <text x="30" y="382">1</text>
              <text x="590" y="382">10</text>
              <text x="2" y="40">WCSS</text>
            </g>
          </svg>
        </div>
      </div>
    </section>

    <section>
      <div class="panel">
        <h2>Cluster Overview</h2>
        <div class="cluster-grid">
          {cluster_cards}
        </div>
      </div>
    </section>

    <section>
      <div class="panel">
        <h2>Cluster Centroids</h2>
        <table>
          <thead><tr><th>Cluster</th><th>Age</th><th>Annual Income (k$)</th><th>Spending Score (1-100)</th></tr></thead>
          <tbody>
            {centroid_rows}
          </tbody>
        </table>
      </div>
    </section>
  </div>
</body>
</html>'''

out_path.write_text(html_out, encoding='utf-8')
print(f'Created {out_path}')
