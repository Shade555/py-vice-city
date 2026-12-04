<div align="center">

# 🌴 py-vice-city

*Procedural Miami & Vice City pixel-art animation built with Python, NumPy, and Pygame.*

![Vice City Procedural Pixel Art](renders/vice_city.gif)

</div>

---

### ✨ Highlights
- **Vectorized NumPy Shader** — Procedural fBm clouds, shimmering ocean waves, radial sunbeams/moonbeams, neon reflections, and crisp dot-matrix pixel cells.
- **4 Times of Day** — **Morning**, **Noon**, **Evening**, and **Night** palettes (see `renders/` for individual `33.3 FPS` seamless GIFs).
- **Pure-Black Foreground Silhouettes** — Swaying coconut palms framing the Ocean Drive Art Deco skyline and pink-purple-blue shoreline.

---

### 🚀 Quick Start

```bash
pip install -r requirements.txt
python vice_city.py
```

**Options & Controls**
- `--mode morning|noon|evening|night` — start in a specific time of day
- `--cycle` — smoothly transition through all 4 times of day
- `1`–`4` switch phase · `C` auto-cycle · `G` toggle pixel grid · `H` toggle HUD · `Space` pause · `S` snapshot
