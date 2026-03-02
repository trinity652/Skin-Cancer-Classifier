"""Legacy SURF + Bag of Visual Words pipeline (preserved from original code).

SURF (Speeded Up Robust Features) is a faster alternative to SIFT.
This module is preserved for historical comparison.

Note: SURF requires opencv-contrib-python with patent-free modules
or a version that includes non-free algorithms.
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class SURFBoVWClassifier:
    """SURF + Bag of Visual Words + SVM classifier.

    Same pipeline as SIFT-BoVW but uses SURF features instead.
    SURF is generally faster but may be less distinctive than SIFT.
    """

    def __init__(self, n_clusters: int = 100, hessian_threshold: float = 500):
        self.n_clusters = n_clusters
        self.hessian_threshold = hessian_threshold
        self.kmeans = None
        self.scaler = StandardScaler()
        self.svm = SVC(kernel="rbf", probability=True)
        self.is_trained = False
        self._surf = None

    @property
    def surf(self):
        if self._surf is None:
            try:
                self._surf = cv2.xfeatures2d.SURF_create(self.hessian_threshold)
            except AttributeError:
                raise RuntimeError(
                    "SURF is not available. Install opencv-contrib-python: "
                    "pip install opencv-contrib-python"
                )
        return self._surf

    def _extract_surf(self, image: np.ndarray) -> np.ndarray | None:
        """Extract SURF descriptors from a single image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        keypoints, descriptors = self.surf.detectAndCompute(gray, None)
        return descriptors

    def _build_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        """Build visual word histogram from descriptors."""
        predictions = self.kmeans.predict(descriptors)
        histogram = np.zeros(self.n_clusters)
        for pred in predictions:
            histogram[pred] += 1
        return histogram

    def train(self, images: list[np.ndarray], labels: list[int]) -> None:
        """Train the SURF-BoVW pipeline."""
        all_descriptors = []
        valid_indices = []
        for i, img in enumerate(images):
            desc = self._extract_surf(img)
            if desc is not None:
                all_descriptors.append(desc)
                valid_indices.append(i)

        stacked = np.vstack(all_descriptors)
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.kmeans.fit(stacked)

        histograms = []
        valid_labels = []
        for i, idx in enumerate(valid_indices):
            desc = self._extract_surf(images[idx])
            if desc is not None:
                hist = self._build_histogram(desc)
                histograms.append(hist)
                valid_labels.append(labels[idx])

        X = np.array(histograms)
        X = self.scaler.fit_transform(X)
        self.svm.fit(X, valid_labels)
        self.is_trained = True

    def predict(self, image: np.ndarray) -> tuple[int, np.ndarray]:
        """Predict class for a single image."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")

        desc = self._extract_surf(image)
        if desc is None:
            return -1, np.zeros(len(self.svm.classes_))

        hist = self._build_histogram(desc)
        hist = self.scaler.transform(hist.reshape(1, -1))
        pred = self.svm.predict(hist)[0]
        proba = self.svm.predict_proba(hist)[0]
        return pred, proba
