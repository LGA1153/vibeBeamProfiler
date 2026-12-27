"""Single-spot detection and iterative integration on native camera pixels."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


MAX_ITERATIONS = 6
CENTER_TOLERANCE = 0.05
WIDTH_TOLERANCE = 0.005
WINDOW_FACTOR = 2.0
MIN_COMPONENT_PIXELS = 9
Box = tuple[int, int, int, int]  # x, y, width, height in the camera ROI


@dataclass(frozen=True)
class Integration:
    """Only accepted frames may contribute to averaging and measured references."""

    status: str = 'full'
    iterations: int = 0
    box: Box | None = None
    center_change: float | None = None
    width_change: float | None = None

    @property
    def accepted(self) -> bool:
        return self.status in ('full', 'fixed', 'stable')


@dataclass(frozen=True)
class Moments:
    x: float
    y: float
    xx: float
    yy: float
    xy: float

    @property
    def projected(self) -> tuple[float, float]:
        return 4 * math.sqrt(self.xx), 4 * math.sqrt(self.yy)

    @property
    def ellipse(self) -> tuple[float, float, float]:
        span = math.hypot(self.xx - self.yy, 2 * self.xy)
        trace = self.xx + self.yy
        return (4 * math.sqrt((trace + span) / 2),
                4 * math.sqrt(max((trace - span) / 2, 0)),
                math.atan2(2 * self.xy, self.xx - self.yy) / 2)

    def window(self) -> Box:
        # Project onto the sensor axes so a rotating ellipse stays inside the box.
        w, h = (round(WINDOW_FACTOR * d) for d in self.projected)
        return round(self.x - (w - 1) / 2), round(self.y - (h - 1) / 2), w, h


def _contains(outer: Box, inner: Box) -> bool:
    x, y, w, h = outer
    u, v, a, b = inner
    return x <= u and y <= v and u + a <= x + w and v + b <= y + h


def moments(image: np.ndarray, x: int = 0, y: int = 0) -> Moments | None:
    """Intensity moments of nonnegative pixels, translated to ROI coordinates."""
    # OpenCV otherwise interprets contiguous Nx2 float32 images as contours.
    if image.shape[1] == 2 and image.dtype == np.float32:
        image = image.astype(np.float64)
    m = cv2.moments(image, binaryImage=False)
    power = m['m00']
    if power <= 0:
        return None
    return Moments(x + m['m10'] / power, y + m['m01'] / power,
                   max(0.0, m['mu20'] / power), max(0.0, m['mu02'] / power),
                   m['mu11'] / power)


def _background(signed: np.ndarray) -> tuple[float, float]:
    # Sample the signed residual before clipping would erase half the noise.
    rows, cols = (max(1, math.ceil(n / 128)) for n in signed.shape)
    sample = signed[::rows, ::cols]
    level = float(np.median(sample))
    deviation = np.abs(sample - level)
    noise = 1.4826 * float(np.median(deviation))
    if noise == 0 and signed.shape[1] > 1:
        # When most values occupy one ADC bin, estimate the scale from adjacent
        # differences. A flat bright region must not itself become the noise
        # estimate. For independent Gaussian samples the 99th percentile of
        # |a-b| is about 2.576 * sqrt(2) standard deviations.
        difference = signed[::rows, 1::cols] - signed[::rows, :-1:cols]
        tails = np.percentile(np.abs(difference), 99, axis=1)
        noise = float(np.median(tails)) / (2.576 * math.sqrt(2))
    return level, noise


def _components(image: np.ndarray, row_peaks: np.ndarray, cutoff: float,
                level: float, threshold: float) -> tuple[Moments | None, str]:
    """Use a lower connectivity check only to distinguish detached bright regions."""
    # Discard only rows and columns that cannot contain a candidate. This saves
    # full-sensor binary masks and contour scans for small isolated spots.
    rows = np.flatnonzero(row_peaks >= cutoff)
    if len(rows) < 2:
        return None, 'small'
    top = int(rows[0])
    band = image[top:rows[-1]+1]
    cols = np.flatnonzero(band.max(axis=0) >= cutoff)
    if len(cols) < 2:
        return None, 'small'
    left = int(cols[0])
    band = band[:, left:cols[-1]+1]
    mask = cv2.compare(band, cutoff, cv2.CMP_GE)
    # A second spot may sit inside a ring. CCOMP puts both on the outer
    # hierarchy level and keeps the ring's hole as a child contour.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    seed = first = connected = None
    regions = []
    largest = 0
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] >= 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < MIN_COMPONENT_PIXELS or min(w, h) < 2:
            continue
        region = mask[y:y+h, x:x+w]
        px, py = map(int, contour[0, 0])
        count, _, _, _ = cv2.floodFill(region, None, (px-x, py-y), 1, flags=8)
        active = region == 1
        region[active] = 0
        if count < MIN_COMPONENT_PIXELS:
            continue
        patch = band[y:y+h, x:x+w]
        # Compare the measured value in the precision of the user's threshold.
        # An array comparison can silently round the threshold down to float32.
        if threshold > cutoff and float(patch[active].max()) < threshold:
            continue
        regions.append((left + x, top + y, w, h))
        if first is None:
            first = (px, py)
        else:
            # Noise can split tiny islands off a broad spot's sloping edges.
            # Check for an intensity gap without blurring or changing weights.
            if connected is None:
                connected = cv2.compare(band, level + .5 * (cutoff - level), cv2.CMP_GE)
                cv2.floodFill(connected, None, first, 1, flags=8)
            if connected[py, px] != 1:
                return None, 'multiple'
        if count > largest:
            weights = np.where(active, patch - level, 0)
            seed = moments(weights, left + x, top + y)
            largest = count
    if seed is None:
        return None, 'small'
    # A faint bridge to a distant secondary spot must never silently exclude it.
    if len(regions) > 1 and not all(_contains(seed.window(), r) for r in regions):
        return None, 'multiple'
    return seed, ''


def _locate(image: np.ndarray, row_peaks: np.ndarray, threshold: float) -> tuple[Moments | None, str]:
    peak = float(row_peaks.max())
    if peak <= 0 or peak < threshold:
        return None, 'empty'
    level, noise = _background(image)
    floor = level + 6 * noise
    if peak <= floor:
        return None, 'weak'
    cutoff = max(floor, level + 0.1 * (peak - level))
    seed, reason = _components(image, row_peaks, cutoff, level, threshold)
    if reason == 'small' and cutoff > max(floor, threshold):
        # A single hot pixel can put the 10% cutoff above a real, dimmer spot.
        lower = cv2.minMaxLoc(image, mask=cv2.compare(image, cutoff, cv2.CMP_LT))[1]
        if lower > floor:
            cutoff = max(floor, level + 0.1 * (lower - level))
            return _components(image, row_peaks, cutoff, level, threshold)
    return seed, reason


def integrate(signed: np.ndarray, row_peaks: np.ndarray,
              threshold: float) -> tuple[Integration, Moments | None, np.ndarray | None]:
    """Return diagnostics, ROI-local moments and the actual final measurement pixels."""
    seed, reason = _locate(signed, row_peaks, threshold)
    if seed is None:
        return Integration(reason), None, None

    height, width = signed.shape

    def invalid(box: Box) -> str:
        if min(box[2:]) < 3:
            return 'small'
        if not _contains((0, 0, width, height), box):
            return 'bounds'
        return ''

    box = seed.window()
    if reason := invalid(box):
        return Integration(reason), None, None
    # THRESH_TOZERO is strict. Use the largest pixel value strictly below
    # Thr. Casting a decimal threshold to float32 can already round it down.
    scalar = signed.dtype.type
    cutoff = float(scalar(threshold)) if threshold > 0 else 0.0
    if threshold > 0 and cutoff >= threshold:
        cutoff = float(np.nextafter(scalar(cutoff), scalar(-np.inf)))
    previous = None
    dc = dw = None
    for step in range(1, MAX_ITERATIONS + 1):
        x, y, w, h = box
        patch = signed[y:y+h, x:x+w]
        pixels = cv2.threshold(patch, cutoff, 0, cv2.THRESH_TOZERO)[1]
        current = moments(pixels, x, y)
        if current is None:
            return Integration('weak', step), None, None
        candidate = current.window()
        if previous is not None:
            dc = math.hypot(current.x - previous.x, current.y - previous.y)
            dw = max(abs(new / old - 1) for new, old in
                     zip(current.projected, previous.projected))
        if reason := invalid(candidate):
            break
        if candidate == box:
            reason = 'fixed'
            break
        if dc is not None and dc < CENTER_TOLERANCE and dw < WIDTH_TOLERANCE:
            reason = 'stable'
            break
        if step == MAX_ITERATIONS:
            reason = 'limit'
            break
        previous, box = current, candidate
    return Integration(reason, step, box, dc, dw), current, pixels
