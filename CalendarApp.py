import cv2
import numpy as np
import requests
import easyocr
import calendar
import re
from PIL import Image
from io import BytesIO
from sklearn.cluster import KMeans
import webcolors

# --------------------------------------------------
# Image loading
# --------------------------------------------------

def load_image(source):
    if source.startswith("http"):
        r = requests.get(source)
        img = Image.open(BytesIO(r.content)).convert("RGB")
    else:
        img = Image.open(source).convert("RGB")

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# --------------------------------------------------
# Colour utilities
# --------------------------------------------------

def closest_colour(rgb):
    best = "unknown"
    min_dist = float("inf")

    for name, hex_val in webcolors.CSS3_NAMES_TO_HEX.items():
        r, g, b = webcolors.hex_to_rgb(hex_val)
        dist = (r-rgb[0])**2 + (g-rgb[1])**2 + (b-rgb[2])**2
        if dist < min_dist:
            min_dist = dist
            best = name

    return best


def extract_dominant_colours(region, k=3):
    pixels = region.reshape(-1, 3)
    pixels = pixels[np.any(pixels < 240, axis=1)]  # ignore white background

    if len(pixels) < 20:
        return []

    kmeans = KMeans(n_clusters=min(k, len(pixels)), n_init=10)
    kmeans.fit(pixels)

    colours = []
    for c in kmeans.cluster_centers_:
        rgb = tuple(map(int, c[::-1]))  # BGR → RGB
        colours.append({
            "rgb": rgb,
            "name": closest_colour(rgb)
        })

    return colours

# --------------------------------------------------
# Month / year detection
# --------------------------------------------------

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTH_PATTERN = re.compile(
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)", re.I
)
YEAR_PATTERN = re.compile(r"(20\d{2})")

def detect_month_headers(ocr_results):
    headers = []

    for bbox, text, conf in ocr_results:
        t = text.lower()

        month_match = MONTH_PATTERN.search(t)
        year_match = YEAR_PATTERN.search(t)

        if month_match:
            month_name = month_match.group(1)
            month = MONTHS[[m for m in MONTHS if m.startswith(month_name[:3])][0]]

            year = int(year_match.group(1)) if year_match else None

            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]

            headers.append({
                "month": month,
                "year": year,
                "x": int(np.mean(xs)),
                "y": int(np.mean(ys))
            })

    # sort top-to-bottom, left-to-right
    headers.sort(key=lambda h: (h["y"], h["x"]))
    return headers

# --------------------------------------------------
# Assign days to months
# --------------------------------------------------

def assign_month(day_y, headers):
    above = [h for h in headers if h["y"] <= day_y]
    return above[-1] if above else None

# --------------------------------------------------
# Main calendar parser
# --------------------------------------------------

def parse_multi_month_calendar(image_source):
    img = load_image(image_source)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    reader = easyocr.Reader(['en'], gpu=False)
    ocr_results = reader.readtext(gray)

    headers = detect_month_headers(ocr_results)
    if not headers:
        raise ValueError("No month headers detected")

    results = []

    for bbox, text, conf in ocr_results:
        if not text.isdigit():
            continue

        day = int(text)
        if day < 1 or day > 31:
            continue

        xs = [int(p[0]) for p in bbox]
        ys = [int(p[1]) for p in bbox]

        cx = int(np.mean(xs))
        cy = int(np.mean(ys))

        header = assign_month(cy, headers)
        if not header or not header["year"]:
            continue

        month = header["month"]
        year = header["year"]

        pad = 30
        h, w, _ = img.shape
        region = img[
            max(0, min(ys)-pad):min(h, max(ys)+pad),
            max(0, min(xs)-pad):min(w, max(xs)+pad)
        ]

        colours = extract_dominant_colours(region)

        results.append({
            "date": f"{year}-{month:02d}-{day:02d}",
            "day": day,
            "month": month,
            "year": year,
            "colours": colours
        })

    return results

# --------------------------------------------------
# Example usage
# --------------------------------------------------

if __name__ == "__main__":
    source = "calendar.png"  # file path or URL

    data = parse_multi_month_calendar(source)

    for entry in data:
        colour_names = {c["name"] for c in entry["colours"]}
        print(
            f"{entry['date']}: "
            f"{', '.join(colour_names) if colour_names else 'no colour'}"
        )
