import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

EARTH_KM = 6371.0088
PALETTE = ['#dc2626','#2563eb','#059669','#9333ea','#ea580c','#0891b2','#be185d','#854d0e']

def cluster_color(label):
    return '#94a3b8' if label < 0 else PALETTE[int(label) % len(PALETTE)]

def analyze(frame, eps_km=5, min_samples=3, centre=None, radius=None):
    out = frame.copy()
    if out.empty:
        out['cluster_id'] = pd.Series(dtype=int)
        return out, pd.DataFrame()
    coords = np.radians(out[['latitude','longitude']].to_numpy(dtype=float))
    out['cluster_id'] = DBSCAN(eps=eps_km/EARTH_KM, min_samples=min_samples, metric='haversine', algorithm='ball_tree').fit_predict(coords)
    rows = []
    for label, group in out[out.cluster_id >= 0].groupby('cluster_id'):
        frp = pd.to_numeric(group['frp'], errors='coerce') if 'frp' in group else pd.Series(dtype=float)
        peak = frp.max()
        distance = float(group.distance_km.min()) if centre is not None and 'distance_km' in group else np.nan
        # Heuristic triage only: not probability, hazard or forecast.
        priority = (100*(0.6*max(0,1-distance/radius)+0.4*min(1,max(0,peak)/50))) if radius and np.isfinite(distance) and np.isfinite(peak) else np.nan
        rows.append({'Cluster':int(label)+1,'Observations':len(group),'Peak FRP (MW)':round(peak,2),'Nearest observation (km)':round(distance,2),'Screening priority (0–100)':round(priority,1)})
    return out, pd.DataFrame(rows)
