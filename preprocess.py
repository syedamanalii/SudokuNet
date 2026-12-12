import cv2

def preprocess(img):
    
    #grayscale the image
    gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #Balancing Contrast, Brightness and Shadows by dividing the image into small tiles and applying histogram equalization to each tile.5
    clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)
    #Bluring the image to reduce noise
    blurred   = cv2.GaussianBlur(equalized, (5, 5), 0)
    
    #turns grayscaled image into binary black and white images with 0 being black and 255 being white.
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 7, 3
    )
    #invert it such that the grid lines are text are white on black background
    inverted = cv2.bitwise_not(thresh)
    #get a rectangular kernel to perform morphological opening
    kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    #morph it to remove some noise like random dots
    morph   = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel)
    result = cv2.dilate(morph, kernel, iterations=1)
    return result
