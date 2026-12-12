import operator
import cv2
import numpy as np

#Find the extreme corners of a polygon based on a comparison function
def find_extreme_corners(polygon, limit_fn, compare_fn):
    section, _ = limit_fn(
        enumerate([compare_fn(pt[0][0], pt[0][1]) for pt in polygon]),
        key=operator.itemgetter(1)
    )
    return int(polygon[section][0][0]), int(polygon[section][0][1])

def clean_helper(square_img):
    h, w      = square_img.shape
    cell_area = h * w
    #Checks if the cell is mostly empty and returns an empty image if so
    if np.count_nonzero(square_img == 0) / cell_area >= 0.98:
        return np.zeros_like(square_img), False

    #Looks for contours white spaces in the image
    contours, _ = cv2.findContours(square_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(square_img), False

    #Find the largest contour which should correspond to the digit
    largest = max(contours, key=cv2.contourArea)
    area    = cv2.contourArea(largest)

    #If the largest contour is too small, it's likely noise, so we return an empty image
    if area < cell_area * 0.008:
        return np.zeros_like(square_img), False

    #Get the bounding box of the largest contour to isolate the digit
    bx, by, bw, bh = cv2.boundingRect(largest)
    
    
    #If the bounding box is too small or has an extreme aspect ratio, it's likely not a valid digit
    if bh < h * 0.15:
        return np.zeros_like(square_img), False
    # If the bounding box is very wide but not tall, it's likely a horizontal line or noise, not a digit
    if bw > 0 and (bw / bh) > 2.5:
        return np.zeros_like(square_img), False

    # Center the digit within the cell to improve recognition accuracy
    # This helps the model to focus on the digit itself rather than its position within the cell
    start_x  = (w - bw) // 2
    start_y  = (h - bh) // 2
    centered = np.zeros_like(square_img)
    centered[start_y:start_y + bh, start_x:start_x + bw] = square_img[by:by + bh, bx:bx + bw]

    return centered, True

#Morphological Line Extraction
def grid_line_helper(img, axis, length=10):
    line_min_width = max(1, img.shape[axis] // length)

    k_size = (1, line_min_width) if axis == 0 else (line_min_width, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, k_size)
    
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

#Hough Line Transform implementation
def draw_lines(img, lines):
    clone = img.copy()
    lines = np.squeeze(lines)

    for rho, theta in lines:
        # find out where the line stretches to and draw them
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * a)
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * a)
        cv2.line(clone, (x1, y1), (x2, y2), (255, 255, 255), 4)
    return clone