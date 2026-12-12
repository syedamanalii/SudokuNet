import cv2
import numpy as np
import tensorflow as tf

import process_helpers

MAX_WARP_SIZE = 450


def find_contours(processed_img, display_img):
    
    #Drawing contours on the display image for debugging purposes
    raw_contours, _ = cv2.findContours(
        processed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not raw_contours:
        return []

    #We sort the contours by area in descending order and filter out small contours that are unlikely to be the puzzle grid
    raw_contours = sorted(raw_contours, key=cv2.contourArea, reverse=True)
    min_area     = processed_img.shape[0] * processed_img.shape[1] * 0.03
    best_contour = None
    best_corners = None
    
    #This loop takes the largest shapes, one by one, and asks them a series of strict questions.
    for contour in raw_contours:
        #Question 1: Are you too small?
        if cv2.contourArea(contour) < min_area: break
        
        #Question 2: Do you have 4 sides?
        perimeter = cv2.arcLength(contour, closed=True)
        approx    = cv2.approxPolyDP(contour, 0.02 * perimeter, closed=True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        tl = process_helpers.find_extreme_corners(contour, min, np.add)  #smallest x+y
        tr = process_helpers.find_extreme_corners(contour, max, np.subtract) #largest x-y
        bl = process_helpers.find_extreme_corners(contour, min, np.subtract) #smallest x-y
        br = process_helpers.find_extreme_corners(contour, max, np.add)  #largest x+y

        #Question 3: Are you a sliver?
        sides = [                                               #Calculates the length of the 4 sides
            np.linalg.norm(np.array(a, np.float32) - np.array(b, np.float32))
            for a, b in [(tl, tr), (tr, br), (br, bl), (bl, tl)]
        ]
        if max(sides) == 0 or min(sides) / max(sides) < 0.4:
            continue

        #Condition passed aka the winner of the shape of the sudoku board 
        best_contour = contour
        best_corners = (tl, tr, bl, br)
        break

    if best_contour is None:
        return []

    #Draws a thick red outline on the winning Sudoku 
    tl, tr, bl, br = best_corners
    cv2.drawContours(display_img, [best_contour], -1, (0, 0, 255), 3)
        
    #Returns the coordinates to pass along to next steps
    return [tl, tr, br, bl]


def warp_image(corners, original_img):
    corners_arr = np.array(corners, dtype=np.float32)
    tl, tr, br, bl = corners_arr
    #Pythagorean theorem (calculating the distance between two points) by np.linalg.norm
    #This block measures the length of all four skewed sides of your Sudoku board
    natural = int(max(
        np.linalg.norm(tr - br), np.linalg.norm(tl - bl),
        np.linalg.norm(br - bl), np.linalg.norm(tl - tr),
    ))
    side = min(natural, MAX_WARP_SIZE)
    #Defines the destination points for the perspective transform, which will be a perfect square of size (side x side).
    dst = np.array([
        [0,        0       ],
        [side - 1, 0       ],
        [side - 1, side - 1],
        [0,        side - 1],
    ], dtype=np.float32)

    #gets the perspective transform matrix that maps the original corners to the destination square and applies it to warp the original image
    matrix = cv2.getPerspectiveTransform(corners_arr, dst)
    return cv2.warpPerspective(original_img, matrix, (side, side)), matrix


def get_grid_lines(binary_img, length=10):
    h_lines = process_helpers.grid_line_helper(binary_img, axis=1, length=length)
    v_lines = process_helpers.grid_line_helper(binary_img, axis=0, length=length)
    return v_lines, h_lines


def create_grid_mask(vertical_lines, horizontal_lines):
    grid = cv2.add(horizontal_lines, vertical_lines)
    grid = cv2.adaptiveThreshold(
        grid, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 235, 2
    )
    grid = cv2.dilate(
        grid, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=2
    )
    hough       = cv2.HoughLines(grid, rho=0.3, theta=np.pi / 90, threshold=200)
    lines_drawn = process_helpers.draw_lines(grid, hough) if hough is not None else grid
    return cv2.bitwise_not(lines_drawn)     #flips colors so lines are white and background is black


def split_into_squares(grid_img):
    cell = grid_img.shape[0] // 9
    #"List Comprehension" that slices the grid image into 81 individual cell images based on the calculated cell size.
    return [
        grid_img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
        for r in range(9) for c in range(9)
    ]

#Finds potential digits in each cell, cleans them up, and centers them within the cell to improve recognition accuracy.
def clean_squares(squares):
    cleaned = []
    for sq in squares:
        img, has_digit = process_helpers.clean_helper(sq)
        cleaned.append(img if has_digit else 0)
    return cleaned


#feed all 81 cells to neural network and get the puzzle as a string 
def recognize_digits(cleaned_squares, inference_fn, confidence_threshold=0.85):
    s = ""
    formatted_squares = []
    location_of_zeroes = set()
    blank_image = np.zeros((32, 32, 1), dtype=np.float32)

    for i in range(len(cleaned_squares)):
        if type(cleaned_squares[i]) == int:
            location_of_zeroes.add(i)
            formatted_squares.append(blank_image)
        else:
            img = cv2.resize(cleaned_squares[i], (32, 32))
            img = img.reshape(32, 32, 1).astype(np.float32) / 255.0
            formatted_squares.append(img)

    formatted_squares = np.array(formatted_squares, dtype=np.float32)
    all_preds = inference_fn(tf.constant(formatted_squares)).numpy()
    confs = np.max(all_preds, axis=1)
    classes = np.argmax(all_preds, axis=1)

    for i in range(len(classes)):
        if i in location_of_zeroes or confs[i] < confidence_threshold:
            s += "0"
        else:
            s += str(classes[i] + 1)

    return s

#Draws the solved digits onto the warped(flattened) image of the sudoku board
def draw_digits_on_warped(warped_img, solution_string, cleaned_squares):
    cell  = warped_img.shape[0] // 9
    font  = cv2.FONT_HERSHEY_SIMPLEX

    for i in range(81):
        if isinstance(cleaned_squares[i], int):
            row, col = i // 9, i % 9
            cx = col * cell + cell // 2
            cy = row * cell + cell // 2
            ch = str(solution_string[i])
            (tw, th), _ = cv2.getTextSize(ch, font, 1.0, 2)
            cv2.putText(warped_img, ch, (cx - tw // 2, cy + th // 2), font, 1.0, (0, 0, 255), 2)

#Take the solved grid (which is a flat square) and project it back onto the original camera frame at the correct angle. AKA Reverese of warp_image
def unwarp_image(warped_img, original_img, corners, time_text):
    corners_arr = np.array(corners, dtype=np.float32)
    h, w        = warped_img.shape[:2]

    src = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=np.float32)
    H, _ = cv2.findHomography(src, corners_arr)
    back  = cv2.warpPerspective(warped_img, H, (original_img.shape[1], original_img.shape[0]))

    cv2.fillConvexPoly(original_img, corners_arr.astype(np.int32), 0)
    result = cv2.add(original_img, back)

    fh, fw = result.shape[:2]
    cv2.putText(result, time_text, (fw - 280, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return result


def draw_debug_overlay(frame, status, puzzle_string=None):
    out    = frame.copy()
    fh, fw = out.shape[:2]

    # Dark bar at the top
    bar = out.copy()
    cv2.rectangle(bar, (0, 0), (fw, 50), (15, 15, 15), -1) 
    cv2.addWeighted(bar, 0.6, out, 0.4, 0, out)
    
    # Draw white text
    cv2.putText(out, status, (15, 33), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 1)

    return out