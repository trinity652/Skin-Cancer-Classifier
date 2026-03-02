"""Legacy SIFT + Bag of Visual Words pipeline (preserved from original code).

This module wraps the original SIFT feature extraction and Bag of Visual Words
classification approach for comparison against modern deep learning methods.
"""

from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class SIFTBoVWClassifier:
    """SIFT + Bag of Visual Words + SVM classifier.

    Traditional pipeline:
    1. Extract SIFT keypoints & descriptors from all images
    2. Cluster descriptors into a visual vocabulary using K-Means
    3. Represent each image as a histogram of visual word occurrences
    4. Train an SVM classifier on these histograms
    """

    def __init__(self, n_clusters: int = 100, svm_kernel: str = "rbf"):
        self.n_clusters = n_clusters
        self.svm_kernel = svm_kernel
        self.sift = cv2.SIFT_create()
        self.kmeans = None
        self.scaler = StandardScaler()
        self.svm = SVC(kernel=svm_kernel, probability=True)
        self.is_trained = False

    def _extract_sift(self, image: np.ndarray) -> np.ndarray | None:
        """Extract SIFT descriptors from a single image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        return descriptors

    def _build_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        """Build visual word histogram from descriptors."""
        predictions = self.kmeans.predict(descriptors)
        histogram = np.zeros(self.n_clusters)
        for pred in predictions:
            histogram[pred] += 1
        return histogram

    def train(self, images: list[np.ndarray], labels: list[int]) -> None:
        """Train the full BoVW + SVM pipeline.

        Args:
            images: List of BGR images.
            labels: List of integer class labels.
        """
        # Extract all descriptors
        all_descriptors = []
        valid_indices = []
        for i, img in enumerate(images):
            desc = self._extract_sift(img)
            if desc is not None:
                all_descriptors.append(desc)
                valid_indices.append(i)

        # Build visual vocabulary
        stacked = np.vstack(all_descriptors)
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.kmeans.fit(stacked)

        # Build histograms
        histograms = []
        valid_labels = []
        for i, idx in enumerate(valid_indices):
            desc = self._extract_sift(images[idx])
            if desc is not None:
                hist = self._build_histogram(desc)
                histograms.append(hist)
                valid_labels.append(labels[idx])

        X = np.array(histograms)
        X = self.scaler.fit_transform(X)

        # Train SVM
        self.svm.fit(X, valid_labels)
        self.is_trained = True

    def predict(self, image: np.ndarray) -> tuple[int, np.ndarray]:
        """Predict class for a single image.

        Args:
            image: BGR image.

        Returns:
            Tuple of (predicted_class, class_probabilities).
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")

        desc = self._extract_sift(image)
        if desc is None:
            return -1, np.zeros(len(self.svm.classes_))

        hist = self._build_histogram(desc)
        hist = self.scaler.transform(hist.reshape(1, -1))

        pred = self.svm.predict(hist)[0]
        proba = self.svm.predict_proba(hist)[0]
        return pred, proba
