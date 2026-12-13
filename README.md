# SudokuNet — Real-Time Sudoku Solver

A computer vision app that detects a Sudoku puzzle via webcam, recognizes digits using a CNN, solves it, and projects the solution back onto the live video feed.

---

## Features

- Detects the Sudoku grid using contour detection and perspective warping
- Recognizes digits with a CNN trained on MNIST + synthetic printed digits
- Solves using Knuth's Algorithm X (exact cover) with a 2-second timeout
- Projects the solution back onto the original camera frame as an AR overlay
- Caches previously seen puzzles for instant re-solving
- Threaded pipeline keeps the camera feed smooth while OCR and solving run in the background

---

## Project Structure

```
├── app.py               # Entry point — camera loop, threading, display
├── process.py           # Grid detection, warping, OCR, digit overlay
├── process_helpers.py   # Corner finding, cell cleaning, line extraction
├── preprocess.py        # Image preprocessing (CLAHE, thresholding, morphology)
├── sudoku.py            # Algorithm X solver with timeout
├── model.py             # CNN architecture
├── model_wrapper.py     # Model loading helper
├── model.hdf5           # Pre-trained weights
└── requirements.txt     # Python dependencies
```

---

## Requirements

- Python 3.8+
- A webcam

```bash
pip install -r requirements.txt
```

Dependencies: `opencv-python`, `numpy`, `tensorflow`, `Pillow`

---

## Getting Started

### Use the pre-trained model (recommended)

```bash
python app.py
```

### Train from scratch

```bash
python train.py
python app.py
```

Training downloads MNIST, generates synthetic digits, trains for up to 20 epochs (stops early at 96% val accuracy), and saves `model.hdf5`.

---

## Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `C` | Clear solution cache and unlock overlay |
| `S` | Save current frame to `Images/Results/` |

---

## Results

**Solved on paper** (hardest difficulty, puzzle #105931 — solved in 0.0058s)

![Solved on paper](Images/Results/SolvedonPaper.png)

**Solved on a digital tablet screen** (solved in 0.0035s)

![Solved on digital screen](Images/Results/SolvedonDigitalScreen.png)

---

## Notes

- Default camera index is `0`. Change `cv2.VideoCapture(0)` in `app.py` if your webcam isn't detected.
- The model is JIT-compiled and warmed up on launch to avoid latency on the first frame.
- Solver credits: [Knuth's Algorithm X by aassaf9](https://www.cs.mcgill.ca/~aassaf9/python/sudoku.txt), licensed under the GNU General Public License.
