from errno import EDEADLK
import cv2
import numpy as np

CARD_WIDTH = 744
CARD_HEIGHT = 1039

def order_points(points):
    # Create a blank image made from zeros using Numpy 
    rect = np.zeros((4, 2), dtype="float32")
    
    sums = points.sum(axis=1);
    diffs = np.diff(points, axis=1)

    # Store rectangles to positions 
    rect[0] = points[np.argmin(sums)] #top-left
    rect[2] = points[np.argmax(sums)] #bottom-right
    rect[1] = points[np.argmax(diffs)] #top-right
    rect[3] = points[np.argmin(diffs)] #bottom-left

    return rect

# image is gonna be the opencv variable of the file of the image
def detect_card(image):
    #store the original image
    original = image.copy();
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); # grayscale the image
    blurred = cv2.GaussianBlur(gray, (5,5), 0); # Blurr the image

    edges = cv2.Canny(blurred,50,150) #get the edges of the image

    # Procura contornos quadrilaterais
    contourns, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contourns = sorted(
        contourns,
        key=cv2.contourArea,
        reverse=True
    )

    card_contour = None
    target_ratio = CARD_WIDTH / CARD_HEIGHT
    best_area = 0
    image_area = image.shape[0] * image.shape[1]

    for contour in contourns:
        perimeter = cv2.arcLength(contour, True)

        approx = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        if len(approx) == 4:
            points = approx.reshape(4, 2).astype("float32")
            ordered = order_points(points)
            width = np.linalg.norm(ordered[1] - ordered[0])
            height = np.linalg.norm(ordered[3] - ordered[0])
            ratio = min(width, height) / max(width, height)
            area = cv2.contourArea(contour)

            if (
                0.55 <= ratio <= 0.85
                and area >= image_area * 0.4
                and area > best_area
            ):
                card_contour = points
                best_area = area
            
    if card_contour is None:
        image_height, image_width = image.shape[:2]
        image_ratio = min(image_width, image_height) / max(image_width, image_height)

        if abs(image_ratio - target_ratio) <= 0.08:
            return image.copy()
        else:
            raise ValueError("Nenhuma carta detectada na imagem!")

    points = order_points(card_contour)

    destination = np.array([
        [0,0],
        [CARD_WIDTH-1,0],
        [CARD_WIDTH-1,CARD_HEIGHT-1],
        [0,CARD_HEIGHT-1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(points, destination);

    warped = cv2.warpPerspective(
        original,
        matrix,
        [CARD_WIDTH, CARD_HEIGHT]
    )

    # return the image post all the processing we made so far
    return warped


