# 🍉 Fruit Ninja — Palm Tracking Edition

Slice flying fruit with your bare hands — no mouse, no controller. This
OpenCV game tracks up to two open palms through your webcam and turns fast
swipes into blade trails: cut fruit for points, chain slices for combo
multipliers, and whatever you do, don't hit the bombs.

![screenshot](screenshot.png)

## How it works

1. **Skin segmentation** — every frame is converted to YCrCb and HSV; both
   masks are combined and cleaned up with morphological operations.
2. **Palm filtering** — contours are kept only when their area, solidity,
   aspect ratio and convexity-defect count look like an open palm, which
   rejects faces, torsos and arms.
3. **Two-hand tracking** — the two largest surviving contours become the
   left and right palms; their centres are smoothed frame-to-frame and
   drawn as the slice trails.

## Features

- Up to 2 simultaneous palm trails (green = left, cyan = right)
- 10 fruit types worth 1–3 points; bombs end the run instantly
- Combo multiplier that grows every 3 chained slices
- Rising difficulty: fruit speed and spawn rate increase over time
- Local top-10 leaderboard (`ninja_scores.json`)
- On-screen skin-tone calibration (press C) and skin-mask debug view (M)

## Requirements

- Python 3.6+
- A webcam
- Packages: `opencv-python`, `numpy`

## Installation

```bash
git clone https://github.com/<your-username>/fruit-ninja-palms.git
cd fruit-ninja-palms
pip install -r requirements.txt
python fruit_ninja_palms.py
```

## Controls

| Key | Action |
|-----|--------|
| SPACE | Start / pause |
| C | Calibrate skin tone (hold your palm in the box for 2 s) |
| M | Toggle the skin-mask debug view |
| R | Restart |
| Q / Esc | Quit |

## Tips for good tracking

- Even lighting and a plain background work best.
- Press C and hold your palm in the box to calibrate your skin tone.
- Show fully OPEN palms — fists and single fingers aren't detected.
- Move fast: slow movement doesn't cut.

## Troubleshooting

- **Window closes immediately** — the app needs a working webcam. Check
  camera permissions (Windows: Settings → Privacy → Camera), close other
  apps using the camera, or try another index in `cv2.VideoCapture(0)`.
- **PALMS: 0/2 all the time** — calibrate (C), improve the lighting, or
  use a plainer background.
- **Linux: camera not opening** — add yourself to the `video` group:
  `sudo usermod -aG video $USER`, then log out and back in.

## License

MIT — see [LICENSE](LICENSE).
