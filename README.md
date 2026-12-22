# dollar-xray

Render host for [@thedollarxray](https://instagram.com/thedollarxray).

- `specs/YYYY-MM-DD.json` — a Reel script (written each weekday by the daily Claude run into the Dropbox "Scripts" folder; the workflow pulls them on a schedule).
- `.github/workflows/render.yml` — renders any new spec into a video in the cloud.
- Videos are served from GitHub Pages at `https://dwelvi.github.io/dollar-xray/videos/YYYY-MM-DD.mp4`, where the Make automation picks them up at 11:30 AM Mountain.
- `render/reelkit.py` — the video engine. `fonts/` — Inter and Noto Color Emoji (SIL Open Font License).
