# Fleet GPS Telemetry Analysis

A Python script that cleans raw GPS data from fleet vehicles and turns it into trip summaries and driving events: distance, duration, speed, fuel use, speeding, idling, and parking.

## How it works
1. **Flatten the nested JSON** (fleet, then vehicles, then pings) into one table with `pd.json_normalize`
2. **Clean the timeline:** convert timestamps, remove duplicate pings (same vehicle and time), and sort by vehicle and time, since pings arrive out of order
3. **Validate coordinates:** count pings with no GPS, out-of-range coordinates, and the (0, 0) position ("null island") that some devices send when they lose signal, and set the bad ones to missing
4. **Calculate distance** between consecutive valid positions of each vehicle with the haversine formula, and the speed those distances imply
5. **Remove GPS jumps:** a ping is a glitch if the implied speed *into* it and *out of* it both exceed 150 km/h. Segments are recalculated after removal so the neighbors connect
6. **Trip summary per vehicle:** driver, distance, duration, average speed (including stops), top speed, and fuel used
7. **Events:** speeding pings (over 80 km/h), idle minutes (engine on and moved less than 20 meters), and parked time (engine off and not moving)

## Example results (sample data)

22 pings received: 1 duplicate, 1 with no GPS, and 1 at (0, 0). One GPS jump was removed: vehicle V01 at 08:12 appeared about 168 km away from the pings on either side.

| Vehicle | Driver | Distance | Duration | Avg speed | Top speed | Fuel used |
|---------|--------|----------|----------|-----------|-----------|-----------|
| V01 | D-100 | 12.53 km | 24 min | 31.3 km/h | 92 km/h | 4% |
| V02 | D-200 | 11.51 km | 21 min | 32.9 km/h | 55 km/h | 5% |

- **Speeding:** V01 at 08:06 (92 km/h)
- **Idling (engine on, not moving):** V01 for 6 minutes
- **Parked, engine off:** V02 from 09:18

## How to run
```bash
python fleet_telemetry.py
```

## What I learned
- Flattening nested JSON with `pd.json_normalize(record_path=..., meta=...)`
- The haversine formula for distance between two GPS points, vectorized with NumPy
- Using `groupby().shift()` to get each vehicle's previous position and time, without mixing vehicles
- Deriving speed from distance and time, and using it to catch impossible positions
- Why a GPS spike is detected by checking the speed both into and out of a point, so a real fast move isn't removed
- Treating missing GPS and the (0, 0) default as invalid data
- Recalculating segments after removing bad pings so the remaining neighbors are linked
- Joining aggregated statistics from two different tables of the same vehicles

## Limitations
- **Simulated data for learning.** Real location data tracks where people go, so it is sensitive personal data and must never be committed to a public repository.
- Haversine is a straight line between pings, so it underestimates road distance, especially across gaps and removed points.
- Jump detection only catches isolated spikes. Two bad pings in a row would both stay, and the first and last ping of each vehicle can't be checked.
- Speeding uses a flat 80 km/h limit. Real limits vary by road, and one ping doesn't show how long a vehicle was speeding.
- Fuel is reported in whole percentages, so on short trips a difference of 1 point is a large share of the total.
- Idle means moved less than 20 meters with the engine on. GPS drift while stopped could push real idling above that.
- Average speed includes stops.

## Dependencies
Requires pandas and NumPy:
```bash
pip install pandas numpy
```
