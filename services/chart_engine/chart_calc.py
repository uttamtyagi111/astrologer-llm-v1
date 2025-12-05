# services/chart_engine/chart_calc.py
import swisseph as swe
from datetime import datetime
import pytz
import math

# Example: compute Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu, Ketu
PLANETS = {
    "Sun": swe.SUN,
    "Moon": swe.MOON,
    "Mars": swe.MARS,
    "Mercury": swe.MERCURY,
    "Jupiter": swe.JUPITER,
    "Venus": swe.VENUS,
    "Saturn": swe.SATURN,
    "Rahu": 10,  # mean node? check swisseph constants or compute true node
    "Ketu": 11
}

def compute_chart(dob, tob, lat, lon, timezone_str="Asia/Kolkata"):
    # dob string 'YYYY-MM-DD', tob 'HH:MM'
    tz = pytz.timezone(timezone_str)
    dt = datetime.strptime(dob + " " + tob, "%Y-%m-%d %H:%M")
    dt = tz.localize(dt)
    jd = swe.julday(dt.year, dt.month, dt.day, dt.hour + dt.minute/60.0 - dt.utcoffset().total_seconds()/3600.0)
    chart = {}
    for name, code in PLANETS.items():
        pos = swe.calc_ut(jd, code)
        deg = pos[0][0] if isinstance(pos[0], (list, tuple)) else pos[0]
        chart[name] = {"deg": deg % 360, "sign": int((deg % 360) // 30) + 1}
    return chart

if __name__ == "__main__":
    print(compute_chart("1990-08-12", "09:42", 26.9124, 75.7873))
