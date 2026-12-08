import json
import numpy as np
import pandas as pd

feed = '''
{"fleet": "Fleet-01", "vehicles": [
 {"vehicle_id": "V01", "driver": "D-100", "pings": [
  {"ts": "2024-01-15T08:00:00Z", "position": {"lat": -23.55, "lon": -46.63}, "speed_kmh": 0, "ignition": true, "fuel_pct": 80},
  {"ts": "2024-01-15T08:02:00Z", "position": {"lat": -23.542, "lon": -46.621}, "speed_kmh": 38, "ignition": true, "fuel_pct": 80},
  {"ts": "2024-01-15T08:04:00Z", "position": {"lat": -23.5332, "lon": -46.6111}, "speed_kmh": 45, "ignition": true, "fuel_pct": 79},
  {"ts": "2024-01-15T08:06:00Z", "position": {"lat": -23.5172, "lon": -46.5931}, "speed_kmh": 92, "ignition": true, "fuel_pct": 79},
  {"ts": "2024-01-15T08:08:00Z", "position": {"lat": null, "lon": null}, "speed_kmh": 50, "ignition": true, "fuel_pct": 79},
  {"ts": "2024-01-15T08:10:00Z", "position": {"lat": -23.4996, "lon": -46.5733}, "speed_kmh": 48, "ignition": true, "fuel_pct": 78},
  {"ts": "2024-01-15T08:12:00Z", "position": {"lat": -21.9916, "lon": -46.5643}, "speed_kmh": 40, "ignition": true, "fuel_pct": 78},
  {"ts": "2024-01-15T08:14:00Z", "position": {"lat": -23.4836, "lon": -46.5553}, "speed_kmh": 42, "ignition": true, "fuel_pct": 78},
  {"ts": "2024-01-15T08:16:00Z", "position": {"lat": -23.4796, "lon": -46.5508}, "speed_kmh": 5, "ignition": true, "fuel_pct": 77},
  {"ts": "2024-01-15T08:18:00Z", "position": {"lat": -23.4796, "lon": -46.5508}, "speed_kmh": 0, "ignition": true, "fuel_pct": 77},
  {"ts": "2024-01-15T08:20:00Z", "position": {"lat": -23.4796, "lon": -46.5508}, "speed_kmh": 0, "ignition": true, "fuel_pct": 77},
  {"ts": "2024-01-15T08:22:00Z", "position": {"lat": -23.4796, "lon": -46.5508}, "speed_kmh": 0, "ignition": true, "fuel_pct": 77},
  {"ts": "2024-01-15T08:24:00Z", "position": {"lat": -23.4716, "lon": -46.5418}, "speed_kmh": 30, "ignition": true, "fuel_pct": 76}
 ]},
 {"vehicle_id": "V02", "driver": "D-200", "pings": [
  {"ts": "2024-01-15T09:06:00Z", "position": {"lat": -23.458, "lon": -46.514}, "speed_kmh": 55, "ignition": true, "fuel_pct": 58},
  {"ts": "2024-01-15T09:09:00Z", "position": {"lat": 0.0, "lon": 0.0}, "speed_kmh": 54, "ignition": true, "fuel_pct": 57},
  {"ts": "2024-01-15T09:21:00Z", "position": {"lat": -23.418, "lon": -46.469}, "speed_kmh": 0, "ignition": false, "fuel_pct": 55},
  {"ts": "2024-01-15T09:18:00Z", "position": {"lat": -23.418, "lon": -46.469}, "speed_kmh": 0, "ignition": false, "fuel_pct": 55},
  {"ts": "2024-01-15T09:03:00Z", "position": {"lat": -23.474, "lon": -46.532}, "speed_kmh": 52, "ignition": true, "fuel_pct": 59},
  {"ts": "2024-01-15T09:00:00Z", "position": {"lat": -23.49, "lon": -46.55}, "speed_kmh": 0, "ignition": true, "fuel_pct": 60},
  {"ts": "2024-01-15T09:12:00Z", "position": {"lat": -23.426, "lon": -46.478}, "speed_kmh": 50, "ignition": true, "fuel_pct": 57},
  {"ts": "2024-01-15T09:15:00Z", "position": {"lat": -23.418, "lon": -46.469}, "speed_kmh": 20, "ignition": true, "fuel_pct": 56},
  {"ts": "2024-01-15T09:06:00Z", "position": {"lat": -23.458, "lon": -46.514}, "speed_kmh": 55, "ignition": true, "fuel_pct": 58}
 ]}
]}
'''

# ---------- 1. Flatten ----------
data = json.loads(feed)
df = pd.json_normalize(data["vehicles"], record_path="pings", meta=["vehicle_id", "driver"])
df = df.rename(columns={"position.lat": "lat", "position.lon": "lon"})

# ---------- 2. Time, duplicates, order ----------
df["ts"] = pd.to_datetime(df["ts"])
received = len(df)
df = df.drop_duplicates(subset=["vehicle_id", "ts"])
duplicates = received - len(df)
df = df.sort_values(["vehicle_id", "ts"]).reset_index(drop=True)

# ---------- 3. Validate coordinates ----------
missing_gps = df["lat"].isnull() | df["lon"].isnull()
bad_range = (df["lat"].abs() > 90) | (df["lon"].abs() > 180)
null_island = (df["lat"] == 0) & (df["lon"] == 0)
df.loc[bad_range | null_island, ["lat", "lon"]] = np.nan

print(f"Pings received: {received} | duplicates: {duplicates} | "
      f"no GPS: {missing_gps.sum()} | out of range: {bad_range.sum()} | at (0, 0): {null_island.sum()}")


# ---------- 4. Distance and segments ----------
def haversine_km(lat1, lon1, lat2, lon2):
    earth_radius = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2 * earth_radius * np.arcsin(np.sqrt(a))


def add_segments(f):
    f = f.copy()
    by_vehicle = f.groupby("vehicle_id")
    f["prev_lat"] = by_vehicle["lat"].shift(1)
    f["prev_lon"] = by_vehicle["lon"].shift(1)
    f["prev_ts"] = by_vehicle["ts"].shift(1)
    f["dist_km"] = haversine_km(f["prev_lat"], f["prev_lon"], f["lat"], f["lon"])
    f["dt_h"] = (f["ts"] - f["prev_ts"]).dt.total_seconds() / 3600
    f["implied_kmh"] = f["dist_km"] / f["dt_h"]
    return f


fixes = df.dropna(subset=["lat", "lon"]).copy()
fixes = add_segments(fixes)

# ---------- 5. Remove GPS jumps ----------
MAX_KMH = 150
speed_in = fixes["implied_kmh"]
speed_out = fixes.groupby("vehicle_id")["implied_kmh"].shift(-1)
glitch = (speed_in > MAX_KMH) & (speed_out > MAX_KMH)

print("\nGPS JUMPS REMOVED")
print(fixes[glitch][["vehicle_id", "ts", "lat", "lon"]])

fixes = fixes[~glitch]
fixes = add_segments(fixes)

# ---------- 6. Trip summary ----------
distance = fixes.groupby("vehicle_id").agg(distance_km=("dist_km", "sum"))
pings = df.groupby("vehicle_id").agg(
    driver=("driver", "first"),
    first_ping=("ts", "min"),
    last_ping=("ts", "max"),
    max_speed=("speed_kmh", "max"),
    fuel_start=("fuel_pct", "first"),
    fuel_end=("fuel_pct", "last"),
)
summary = pings.join(distance)
summary["duration_min"] = (summary["last_ping"] - summary["first_ping"]).dt.total_seconds() / 60
summary["avg_kmh"] = summary["distance_km"] / (summary["duration_min"] / 60)
summary["fuel_used_pct"] = summary["fuel_start"] - summary["fuel_end"]

summary["distance_km"] = summary["distance_km"].round(2)
summary["duration_min"] = summary["duration_min"].round(0)
summary["avg_kmh"] = summary["avg_kmh"].round(1)

print("\nTRIP SUMMARY")
print(summary[["driver", "distance_km", "duration_min", "avg_kmh", "max_speed", "fuel_used_pct"]])

# ---------- 7. Events ----------
SPEED_LIMIT = 80
speeding = df[df["speed_kmh"] > SPEED_LIMIT]
print("\nSPEEDING PINGS")
print(speeding[["vehicle_id", "ts", "speed_kmh"]])

idle = fixes[(fixes["dist_km"] < 0.02) & (fixes["ignition"])].copy()
idle["idle_min"] = idle["dt_h"] * 60
print("\nIDLE MINUTES (engine on, not moving)")
print(idle.groupby("vehicle_id")["idle_min"].sum().round(0))

parked = fixes[(fixes["dist_km"] < 0.02) & (~fixes["ignition"])]
print("\nPARKED, ENGINE OFF")
print(parked[["vehicle_id", "ts"]])