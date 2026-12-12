import threading, queue
import time
import os
from collections import OrderedDict

import cv2
import numpy as np
import tensorflow as tf

import preprocess, process, sudoku, model_wrapper

# Camera
cap = cv2.VideoCapture(0)    #Use 1 if there's an external webcam.
cap.set(3, 960); cap.set(4, 720); cap.set(10, 150)  # width, height, brightness
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam.")

# Model
print("Loading model…")
digit_model = model_wrapper.load_or_train_model(model_path="model.hdf5")

@tf.function
def run_inference(batch):
    return digit_model(batch, training=False)

print("Warming up…")
run_inference(tf.constant(np.zeros((81, 32, 32, 1), dtype=np.float32)))
print("Ready.\n")

# Threading primitives and shared state
_frame_lock    = threading.Lock()
_frame_event   = threading.Event()
_latest_frame  = None
_display_frame = None       
_stop          = threading.Event()
_force_unlock  = threading.Event()

CACHE_MAX    = 128
puzzle_cache = OrderedDict()

def _cache_put(key, value):
    puzzle_cache[key] = value
    if len(puzzle_cache) > CACHE_MAX:
        puzzle_cache.popitem(last=False)

# Dedicated solver thread
_solve_queue = queue.Queue(maxsize=1)

def _solver_worker():
    while not _stop.is_set():
        try:
            key = _solve_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        sol, t_text = sudoku.solve_wrapper(key)
        _cache_put(key, [sol, t_text] if sol else False)

threading.Thread(target=_solver_worker, daemon=True).start()

# Pipeline worker
UNLOCK_AFTER = 8    # consecutive no-grid frames before releasing the sticky lock

def _pipeline():
    global _display_frame

    locked = False
    locked_sol = locked_mask = locked_t_text = None
    no_grid_streak = 0
    submitted = set()  

    def _unlock():
        nonlocal locked, locked_sol, locked_mask, locked_t_text, no_grid_streak
        locked = False
        locked_sol = locked_mask = locked_t_text = None
        no_grid_streak = 0

    def _render(warped_color, corners, sol, mask, t_text, frame):
        out = warped_color.copy()
        process.draw_digits_on_warped(out, sol, mask)
        return process.unwarp_image(out, frame.copy(), corners, t_text)

    while not _stop.is_set():
        if not _frame_event.wait(timeout=0.05):
            continue
        _frame_event.clear()

        if _force_unlock.is_set():
            _force_unlock.clear()
            _unlock()
            submitted.clear()

        with _frame_lock:
            if _latest_frame is None:
                continue
            frame = _latest_frame.copy()

        debug   = frame.copy()
        display = frame

        try:
            corners = process.find_contours(preprocess.preprocess(frame), debug)

            if not corners:
                no_grid_streak += 1
                if locked and no_grid_streak >= UNLOCK_AFTER:
                    _unlock()
                display = process.draw_debug_overlay(
                    debug, "Searching for Sudoku..."
                )

            else:
                no_grid_streak  = 0
                warped_color, _ = process.warp_image(corners, frame)

                if locked:
                    display = _render(warped_color, corners, locked_sol, locked_mask, locked_t_text, frame)

                else:
                    # Full OCR path
                    warped_bin = preprocess.preprocess(warped_color)
                    v, h       = process.get_grid_lines(warped_bin)
                    gmask      = process.create_grid_mask(v, h)
                    cells      = process.clean_squares(
                        process.split_into_squares(cv2.bitwise_and(warped_bin, gmask))
                    )
                    puzzle = process.recognize_digits(cells, run_inference)
                    found  = 81 - puzzle.count("0")
                    cached = puzzle_cache.get(puzzle)

                    if cached is False:
                        display = process.draw_debug_overlay(
                            debug, f"No solution ({found} digits)", puzzle
                        )
                    elif cached is not None:
                        sol, t_text = cached
                        locked, locked_sol, locked_mask, locked_t_text = True, sol, cells, t_text
                        display = _render(warped_color, corners, sol, cells, t_text, frame)
                    elif found < 17:
                        display = process.draw_debug_overlay(
                            debug, f"Only {found} digits — need at least 17", puzzle
                        )
                    else:
                        # Submit to solver (non-blocking) only once per unique string
                        if puzzle not in submitted:
                            try:
                                _solve_queue.put_nowait(puzzle)
                                submitted.add(puzzle)
                            except queue.Full:
                                pass    # another puzzle is being solved; retry next frame
                        display = process.draw_debug_overlay(
                            debug, f"Solving… ({found} digits found)", puzzle
                        )

        except Exception as e:
            display = process.draw_debug_overlay(frame, f"Error: {e}")
            print(f"[worker] {e}")

        _display_frame = display    # atomic GIL assignment

threading.Thread(target=_pipeline, daemon=True).start()
print("Q — quit  |  C — clear cache  |  S — save image\n")

# Main loop 
while True:
    ok, frame = cap.read()
    if not ok:
        print("Camera read failed.")
        break

    with _frame_lock:
        _latest_frame = frame
    _frame_event.set()

    cv2.imshow("SudokuNet",
               _display_frame if _display_frame is not None else frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q")):
        break
    if key in (ord("c"), ord("C")):
        puzzle_cache.clear()
        _force_unlock.set()
        print("[cache cleared — overlay unlocked]")
    if key in (ord("s"), ord("S")):
        # Grab the frame currently on screen
        frame_to_save = _display_frame if _display_frame is not None else frame

        save_dir = os.path.join("Images", "Results")
        os.makedirs(save_dir, exist_ok=True)
        filename = f"sudoku_solved_{int(time.time())}.png"
        filepath = os.path.join(save_dir, filename)
        
        cv2.imwrite(filepath, frame_to_save)
        print(f"[Success] Saved screenshot to {filepath}")

# Shutdown
_stop.set()
_frame_event.set()
cv2.destroyAllWindows()
cap.release()