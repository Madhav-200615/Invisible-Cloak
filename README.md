# Interactive Any-Color Invisibility Cloak

A real-time computer vision invisibility cloak built with **Python**, **OpenCV**, and **NumPy**. Unlike basic implementations locked to a single hardcoded color, this system supports **any solid-colored cloth** via interactive drag-box HSV calibration while isolating only the largest cloth contour so your face, hands, and body remain completely visible.

## Features

- **Any-Color Drag-Box Calibration:** Click and drag a rectangle inside any colored cloth (including red and magenta via circular Hue wrap-around handling) to sample its exact HSV distribution.
- **Multi-Shade Fold Refinement:** Right-click on shadowed folds or bright reflections to append additional shade samples to your active cloth profile without resetting.
- **Single-Contour Cloak Isolation:** Filters contours to retain only the largest detected cloth region, preventing skin tones or background objects from disappearing.
- **Countdown Median Background Capture:** Provides a 3-second on-screen countdown so you can step out of view before averaging 45 frames into a noise-free reference background.
- **Gaussian Alpha Feathering:** Smooths mask borders with morphological filtering and Gaussian blurring to eliminate jagged edges.

## How It Works

1. **Stage 1 — Clean Background Modeling:** Pressing `SPACE` triggers a 3-second countdown, then captures 45 frames and computes a per-pixel temporal median image to remove sensor grain.
2. **Stage 2 — Percentile HSV Calibration:** Dragging a rectangle over the cloth extracts the 10th–90th percentile HSV bounds (with a saturation floor of `45` to reject dull skin/wall tones and circular `0/180` Hue wrap-around math for reds).
3. **Stage 3 — Contour Filtering & Alpha Compositing:** Morphological opening separates hands from the fabric, contour area selection isolates only the largest cloth region, and a `15×15` Gaussian-blurred alpha mask blends the saved background seamlessly over the cloak.

## Installation

1. Clone this repository:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/invisibility-cloak.git](https://github.com/YOUR_USERNAME/invisibility-cloak.git)
   cd invisibility-cloak
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Keep your webcam stationary on a desk or tripod and run:
   ```bash
   python cloak.py
   ```
2. Press **`SPACE`** and immediately **step out of the camera frame** during the 3-second red countdown.
3. Step back in holding any solid-colored cloth (bright **blue**, **green**, **purple**, or **yellow** work best) and **click-and-drag a small rectangle in the center of the cloth** (away from your fingers).
4. If shadows in cloth folds still show slightly, **right-click directly on the visible crease** to add that shade.

### Controls

| Mouse / Key / Slider | Action |
| :--- | :--- |
| **`SPACE` / `r`** | Start 3-second countdown to capture or refresh the empty background |
| **Left-Click + Drag** | Select the target cloth region inside the center of the fabric |
| **Right-Click** | Add extra shadow or highlight samples to the current cloth profile |
| **`c`** | Clear the selected cloth color to calibrate a new cloth |
| **`m`** | Toggle black-and-white mask debug view |
| **`q`** | Quit the application |
| **Hue Margin** | Adjusts color hue tolerance around the sampled cloth |
| **Shade Margin** | Adjusts saturation and brightness tolerance for folds/shadows |
| **Min Cloak Size** | Sets the minimum contour area threshold to ignore small noise |

## Tech Stack

- **Python 3**
- **OpenCV (`opencv-python`)** — Video capture, BGR-to-HSV conversion, morphological filtering, contour isolation, Gaussian blur
- **NumPy** — Temporal median background calculation, percentile bounds, vectorized alpha blending

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
