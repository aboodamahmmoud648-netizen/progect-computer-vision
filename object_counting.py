"""
Automatic Object Counting System
Counts objects (coins, buttons, beans...) in an image using OpenCV.

Usage:
    python object_counting.py image.jpg      # your own image
    python object_counting.py --demo         # generate a test image and run on it
"""
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")           # remove this line if you want a pop-up window
import matplotlib.pyplot as plt


def make_demo_image(path="demo_coins.png"):
    """Create a synthetic image of coins on a white background."""
    img = np.full((500, 700, 3), 235, np.uint8)
    rng = np.random.default_rng(1)
    centers = [(100, 100), (250, 120), (420, 90), (580, 130), (150, 270),
               (320, 250), (500, 290), (90, 410), (260, 400), (430, 410),
               (600, 420)]
    for (x, y) in centers:
        r = int(rng.integers(35, 50))
        cv2.circle(img, (x, y), r, (60, 120, 180), -1)
        cv2.circle(img, (x, y), r - 10, (90, 150, 210), 2)
    noise = rng.normal(0, 8, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(path, img)
    return path


def count_objects(path, min_area=300):
    # 1) Read the image
    original = cv2.imread(path)
    if original is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    # 2) Grayscale + Gaussian blur (reduce noise)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3) Thresholding (Otsu picks the best threshold automatically)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Make sure objects are WHITE and background BLACK
    # (if most border pixels are white, the background is white -> invert)
    border = np.concatenate([thresh[0], thresh[-1], thresh[:, 0], thresh[:, -1]])
    if border.mean() > 127:
        thresh = cv2.bitwise_not(thresh)

    # 4) Morphology
    kernel = np.ones((5, 5), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)   # remove small noise
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=2) # fill small holes
    eroded = cv2.erode(closing, kernel, iterations=1)    # shrink -> separate touching objects
    dilated = cv2.dilate(eroded, kernel, iterations=1)   # grow back to original size

    # 5) Find contours and filter by area
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) > min_area]

    # 6) Draw results
    result = original.copy()
    for i, c in enumerate(valid, start=1):
        cv2.drawContours(result, [c], -1, (0, 255, 0), 2)
        x, y, w, h = cv2.boundingRect(c)
        cv2.putText(result, str(i), (x + w // 2 - 8, y + h // 2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(result, f"Total objects: {len(valid)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    steps = [("Original", original), ("Grayscale", gray), ("Threshold", thresh),
             ("Opening", opening), ("Closing", closing),
             ("Erosion + Dilation", dilated), (f"Result: {len(valid)} objects", result)]
    return len(valid), steps


def show(steps, out="result.png"):
    cols = 4
    rows = (len(steps) + cols - 1) // cols
    plt.figure(figsize=(16, 4 * rows))
    for i, (title, im) in enumerate(steps, start=1):
        plt.subplot(rows, cols, i)
        if im.ndim == 2:
            plt.imshow(im, cmap="gray")
        else:
            plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=100)
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "--demo":
        img_path = make_demo_image()
    else:
        img_path = sys.argv[1]
    total, steps = count_objects(img_path)
    print(f"Total objects detected: {total}")
    show(steps)

# python Object_Counting.py