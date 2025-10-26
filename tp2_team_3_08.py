import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Utility functions
# -----------------------------

def convert_to_hsv(rgb_img):
    """Convert RGB image to HSV color space."""
   ## return cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)

def gaussian_filter(img, sigma=1.5):
    """Apply Gaussian blur."""
    return cv2.GaussianBlur(img, (5, 5), sigma)

def sobel_filter(gray_img):
    """Apply Sobel filter to detect edges."""
    grad_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    edges = cv2.magnitude(grad_x, grad_y)
    edges = np.uint8(np.clip(edges, 0, 255))
    return edges

def detect_circles(gray_img):
    """Detects if a large circle is present. Returns 1 if found, 0 otherwise."""
    blurred_img = gaussian_filter(gray_img, sigma=1.5)
    circles = cv2.HoughCircles(
        blurred_img,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=30,
        param1=150,
        param2=50,
        minRadius=20,
        maxRadius=50
    )
    return 1 if circles is not None else 0

def count_lines(gray_img):
    """Counts the number of lines in an image using Hough Line Transform."""
    edges = sobel_filter(gray_img)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=30,
        maxLineGap=10
    )
    return len(lines) if lines is not None else 0

# -----------------------------
# Feature extraction
# -----------------------------

def extract_features(rgb_img):
    """
    Extracts 8 features from a cleaned RGB image (100x100x3).
    Returns values in the order:
    hue_mean, hue_std, saturation_mean, saturation_std,
    value_mean, value_std, number_lines, has_circle
    """
    # Convert to HSV
    hsv_img = convert_to_hsv(rgb_img)
    h, s, v = cv2.split(hsv_img)

    # Color statistics
    hue_mean, hue_std = np.mean(h), np.std(h)
    sat_mean, sat_std = np.mean(s), np.std(s)
    val_mean, val_std = np.mean(v), np.std(v)

    # Shape features
    gray_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    num_lines = count_lines(gray_img)
    has_circle = detect_circles(gray_img)

    return [
        hue_mean,
        hue_std,
        sat_mean,
        sat_std,
        val_mean,
        val_std,
        num_lines,
        has_circle
    ]

# -----------------------------
# Data pipeline
# -----------------------------

def build_dataset(metadata_csv, output_csv="features.csv"):
    """
    Reads metadata CSV, extracts features for each image,
    and saves final dataset as a new CSV.
    """
    df = pd.read_csv(metadata_csv)

    feature_rows = []
    for idx, row in df.iterrows():
        img_path = row['image_path']
        label = row['label']  # assuming metadata has a 'label' column

        if not os.path.exists(img_path):
            print(f"Warning: {img_path} not found, skipping.")
            continue

        # Load and clean image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # ensure RGB
        img = cv2.resize(img, (100, 100))           # resize to 100x100

        # Extract features
        features = extract_features(img)

        # Append metadata + features
        feature_rows.append([img_path, label] + features)

    # Build final DataFrame
    columns = [
        "image_path", "label",
        "hue_mean", "hue_std",
        "saturation_mean", "saturation_std",
        "value_mean", "value_std",
        "number_lines", "has_circle"
    ]
    final_df = pd.DataFrame(feature_rows, columns=columns)

    # Save to CSV
    final_df.to_csv(output_csv, index=False)
    print(f"✅ Features saved to {output_csv}")

    return final_df

# -----------------------------
# Visualization
# -----------------------------

def plot_features(df, x_feature="hue_mean", y_feature="saturation_mean"):
    """
    Scatter plot of two features, colored by class label. Red and blue for two classes.
    """
    plt.figure(figsize=(8, 6))
    labels = df['label'].unique()
    for label in labels:
        subset = df[df['label'] == label]
        plt.scatter(subset[x_feature], subset[y_feature], label=label, alpha=0.7)

    plt.xlabel(x_feature)
    plt.ylabel(y_feature)
    plt.title(f"Scatter Plot: {x_feature} vs {y_feature}")
    plt.legend()
    plt.show()

# -----------------------------
# Example usage
# -----------------------------

if __name__ == "__main__":
    # Step 1: Build dataset
    dataset = build_dataset("img_metadata.csv", output_csv="features.csv")

    # Step 2: Plot two features
    plot_features(dataset, x_feature="hue_mean", y_feature="saturation_mean")