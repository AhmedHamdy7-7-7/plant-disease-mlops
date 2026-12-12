"""Supplement global hashes with local feature matches across rotated or shifted views."""

import cv2
import numpy as np
import pandas as pd

from . import RAW


def local_matches(valid: pd.DataFrame) -> pd.DataFrame:
    """Retrieve pairs by descriptor votes and verify an approximate similarity transform."""
    cv2.setRNGSeed(42)
    cv2.setNumThreads(1)
    detector = cv2.SIFT_create(nfeatures=180)
    points, descriptors, paths = [], [], []
    for path in valid.path:
        im = cv2.imread(str(RAW / path), cv2.IMREAD_GRAYSCALE)
        kp, des = detector.detectAndCompute(im, None)
        if des is None:
            continue
        paths.append(path)
        points.append(np.float32([k.pt for k in kp]))
        descriptors.append(des)

    # Retrieve several neighbors per descriptor, ignoring features from the query image.
    index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    index.add(descriptors)
    index.train()
    matcher = cv2.BFMatcher()
    results = []
    seen = set()
    for i, features in enumerate(descriptors):
        votes = []
        for matches in index.knnMatch(features, k=4):
            other = [m for m in matches if m.imgIdx != i]
            if len(other) >= 2 and other[0].distance < 0.86 * other[1].distance:
                votes.append(other[0].imgIdx)
        for j in np.flatnonzero(np.bincount(votes, minlength=len(paths)) >= 4):
            key = tuple(sorted((i, int(j))))
            if key in seen:
                continue
            seen.add(key)
            matches = [a for a,b in matcher.knnMatch(features, descriptors[j], k=2)
                       if a.distance < 0.75 * b.distance]
            if len(matches) < 6:
                continue
            a = np.float32([points[i][m.queryIdx] for m in matches])
            b = np.float32([points[j][m.trainIdx] for m in matches])
            transform, mask = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=4)
            if transform is None or mask.sum() < 6:
                continue
            spread = cv2.contourArea(cv2.convexHull(a[mask.ravel() == 1]))
            if spread >= 300:
                results.append((paths[key[0]], paths[key[1]], int(mask.sum()), round(spread)))
    return pd.DataFrame(results, columns=["left", "right", "inliers", "area"]).sort_values(
        ["inliers","left","right"], ascending=[False, True, True], ignore_index=True)
