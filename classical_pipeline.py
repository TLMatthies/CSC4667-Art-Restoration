"""Classical damage segmentation after Deng & Yu (2022), and its parameter tuning.

Pipeline: weighted HSV multi-dimensional gradient -> guided filter -> Otsu initial mask
-> tensor voting -> union with the stick saliency map -> hole filling.
The same functions as csc_4667_checkpoint2.ipynb, collected here for the comparison notebook.
"""

from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from metrics import pixel_counts, scores

# Deng & Yu HSV channel weights (w_h, w_s, w_v)
PAPER_WEIGHTS = (0.1, 0.8, 0.1)


def read_image(image_path):
    return cv2.imread(str(image_path))


def read_label(label_path):
    # Labels are not strictly 0/255, so any value above 127 is damage
    return cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE) > 127


# ---------------------------------------------------------------------------
# Multi-dimensional gradient (Eqs. 1-9)
# ---------------------------------------------------------------------------

def hsv_derivatives(img, circular_hue=False, blur_sigma=0):
    # Sobel x and y derivatives of the H, S, V channels of a BGR image, stacked on the last axis.
    # circular_hue=True differentiates hue as an angle, removing the false edge where hue wraps
    # from 179 to 0. blur_sigma > 0 applies a Gaussian pre-blur. Both are extensions to the paper
    # and are only used in tuning.
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)

    # OpenCV 8-bit HSV has H in [0, 179] and S, V in [0, 255]; all three are scaled to [0, 1]
    h = hsv[:, :, 0] / 180.0
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0

    if circular_hue:
        # d(angle) = cos * d(sin) - sin * d(cos), divided by 2*pi so one full hue turn is 1
        h_angle = h * 2 * np.pi
        cos_h, sin_h = np.cos(h_angle), np.sin(h_angle)

        def hue_derivative(dx, dy):
            d_sin = cv2.Sobel(sin_h, cv2.CV_32F, dx, dy, ksize=3)
            d_cos = cv2.Sobel(cos_h, cv2.CV_32F, dx, dy, ksize=3)
            return (cos_h * d_sin - sin_h * d_cos) / (2 * np.pi)
    else:
        def hue_derivative(dx, dy):
            return cv2.Sobel(h, cv2.CV_32F, dx, dy, ksize=3)

    dx = np.stack([
        hue_derivative(1, 0),
        cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3)
    ], axis=-1)
    dy = np.stack([
        hue_derivative(0, 1),
        cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3),
        cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3)
    ], axis=-1)
    return dx, dy


def compute_gradient_dot_products(u1, u2):
    gxx = np.sum(u1 * u1, axis=-1)
    gyy = np.sum(u2 * u2, axis=-1)
    gxy = np.sum(u1 * u2, axis=-1)
    return gxx, gyy, gxy


def calculate_theta(gxx, gyy, gxy):
    return 0.5 * np.arctan2(2 * gxy, gxx - gyy)


def generate_gradient_image(gxx, gyy, gxy, theta):
    return (1/2 * (gxx + gyy) + 1/2 * (gxx - gyy) * np.cos(2*theta) + gxy * np.sin(2*theta)) ** (1/2)


def gradient_from_derivatives(dx, dy, weights=PAPER_WEIGHTS):
    # Sobel is linear, so weighting the channel derivatives gives u1 and u2,
    # the derivatives of the weighted image
    w = np.asarray(weights, np.float32)
    gxx, gyy, gxy = compute_gradient_dot_products(dx * w, dy * w)
    return generate_gradient_image(gxx, gyy, gxy, calculate_theta(gxx, gyy, gxy))


# ---------------------------------------------------------------------------
# Guided filter (Eqs. 10-13) and initial mask (Eqs. 14-15)
# ---------------------------------------------------------------------------

def normalize_robust(img, pct=99.5):
    # Scale to [0, 1], clipping at the given percentile so a few extreme pixels do not compress the range
    hi = np.percentile(img, pct)
    return np.clip(img / hi, 0, 1).astype(np.float32) if hi > 0 else np.zeros_like(img, np.float32)


def guided_filter(gradient, radius=8, eps=0.01):
    # The normalized gradient is both guide and input, so eps is in fixed [0, 1] units.
    # The paper's r = 8 is used as the OpenCV window radius.
    g = normalize_robust(gradient)
    return cv2.ximgproc.createGuidedFilter(guide=g, radius=radius, eps=eps).filter(g)


def make_initial_mask(guided, threshold="otsu"):
    # Keeps the filtered grey value where it is at or above the threshold t, zero elsewhere.
    # threshold="otsu" is the paper; a number in [0, 1] is a fixed threshold, used in tuning.
    # The paper's subsequent brightness enhancement step is unspecified and not applied.
    q = (normalize_robust(guided) * 255).astype(np.uint8)
    if threshold == "otsu":
        t, _ = cv2.threshold(q, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        t = threshold * 255
    return np.where(q >= t, q / 255.0, 0).astype(np.float32)


# ---------------------------------------------------------------------------
# Tensor voting (Eqs. 16-18)
# ---------------------------------------------------------------------------

def eigen_2x2(txx, txy, tyy):
    # Closed-form eigen-decomposition of the symmetric 2x2 tensor at every pixel
    tr = (txx + tyy) / 2
    d = np.sqrt(((txx - tyy) / 2) ** 2 + txy ** 2)
    normal_angle = 0.5 * np.arctan2(2 * txy, txx - tyy)  # direction of e1
    return tr + d, tr - d, normal_angle


@lru_cache(maxsize=None)
def stick_field(sigma, normal_angle):
    # Eq. 17: votes cast by a stick voter at the origin whose normal is at normal_angle.
    # Returns the xx, xy, yy components of DF(s, k, sigma) * e_p e_p^T on a (6σ+1)^2 grid
    r = int(np.ceil(3 * sigma))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)

    # Rotate coordinates so the voter's tangent lies along +x
    t = normal_angle - np.pi / 2
    xr = np.cos(t) * x + np.sin(t) * y
    yr = -np.sin(t) * x + np.cos(t) * y

    l = np.hypot(xr, yr)
    phi = np.arctan2(yr, xr)
    # Votes go both ways along the tangent: receivers behind the voter are folded onto the front
    phi = np.where(phi > np.pi / 2, phi - np.pi, np.where(phi < -np.pi / 2, phi + np.pi, phi))

    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(phi == 0, l, phi * l / np.sin(phi))  # arc length
        k = np.where(l == 0, 0, 2 * np.sin(phi) / l)       # curvature
    c = -16 * np.log(0.1) * (sigma - 1) / np.pi ** 2
    df = np.exp(-(s ** 2 + c * k ** 2) / sigma ** 2)
    df[np.abs(phi) > np.pi / 4] = 0  # no votes beyond 45 degrees from the tangent

    # Receiver normal = voter normal rotated by 2*phi along the osculating circle
    a = normal_angle + 2 * phi
    nx, ny = np.cos(a), np.sin(a)
    return tuple((df * comp).astype(np.float32) for comp in (nx * nx, nx * ny, ny * ny))


@lru_cache(maxsize=None)
def ball_field(sigma, n_bins=36):
    # A ball tensor votes like stick tensors of every orientation at once
    fields = [stick_field(sigma, (b + 0.5) * np.pi / n_bins) for b in range(n_bins)]
    return tuple(np.mean([f[i] for f in fields], axis=0) for i in range(3))


def convolve_field(strength, field):
    # Every voting field is point-symmetric, so filter2D's correlation equals convolution
    return [cv2.filter2D(strength, -1, f, borderType=cv2.BORDER_CONSTANT) for f in field]


def stick_vote(strength, normal_angle, sigma, n_bins=36):
    txx, txy, tyy = (np.zeros_like(strength) for _ in range(3))
    bins = np.minimum((np.mod(normal_angle, np.pi) / np.pi * n_bins).astype(int), n_bins - 1)
    for b in range(n_bins):
        s_b = np.where(bins == b, strength, 0).astype(np.float32)
        if not s_b.any():
            continue
        vxx, vxy, vyy = convolve_field(s_b, stick_field(sigma, (b + 0.5) * np.pi / n_bins))
        txx += vxx
        txy += vxy
        tyy += vyy
    return txx, txy, tyy


def tensor_voting(initial_mask, sigma=8):
    # Pass 1: every token is a ball tensor; the ball vote gives each token an orientation
    strength = initial_mask.astype(np.float32)
    _, _, normal_angle = eigen_2x2(*convolve_field(strength, ball_field(sigma)))

    # Pass 2: tokens become stick tensors with that orientation and vote densely
    l1, l2, _ = eigen_2x2(*stick_vote(strength, normal_angle, sigma))
    return l1 - l2, l2  # stick saliency (S_map), ball saliency


# ---------------------------------------------------------------------------
# Complete mask (Eq. 19)
# ---------------------------------------------------------------------------

def tv_union(initial_mask, s_map):
    # Union of the initial mask and the Otsu-binarized stick saliency map
    s_8bit = (normalize_robust(s_map) * 255).astype(np.uint8)
    _, s_binary = cv2.threshold(s_8bit, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (initial_mask > 0) | (s_binary > 0)


def segment_stages(img_bgr, circular_hue=False, weights=PAPER_WEIGHTS, blur_sigma=0, radius=8,
                   eps=0.01, threshold="otsu", sigma=8, with_tv=True):
    # Binary mask after each pipeline stage. The defaults are the paper's parameters.
    dx, dy = hsv_derivatives(img_bgr, circular_hue, blur_sigma)
    gradient = gradient_from_derivatives(dx, dy, weights)
    initial = make_initial_mask(guided_filter(gradient, radius, eps), threshold)
    stages = {"Initial mask": initial > 0, "Initial + fill": binary_fill_holes(initial > 0)}
    if with_tv:
        s_map, _ = tensor_voting(initial, sigma)
        union = tv_union(initial, s_map)
        stages.update({"TV union": union, "Complete mask": binary_fill_holes(union)})
    return stages


def segment(img_bgr, stage="Complete mask", **params):
    # Mask at the chosen stage; the paper's output is the complete mask.
    # Tensor voting is skipped when the stage comes before it.
    with_tv = stage not in ("Initial mask", "Initial + fill")
    return segment_stages(img_bgr, with_tv=with_tv, **params)[stage]


# ---------------------------------------------------------------------------
# Tuning and evaluation
# ---------------------------------------------------------------------------

PAPER_UPSTREAM = dict(weights=PAPER_WEIGHTS, blur_sigma=0, radius=8, eps=0.01, threshold="otsu")


def random_upstream_configs(rng, n_configs):
    # The paper's upstream parameters followed by n_configs random ones.
    # Only the relative HSV weights matter, since the gradient is normalized before filtering.
    def pick(options):
        return options[rng.integers(len(options))]

    configs = [dict(PAPER_UPSTREAM)]
    for _ in range(n_configs):
        configs.append(dict(
            weights=tuple(float(w) for w in np.round(rng.dirichlet([1, 1, 1]), 3)),
            blur_sigma=pick([0, 1, 2]),
            radius=pick([2, 4, 8, 16]),
            eps=pick([0.001, 0.01, 0.05, 0.1, 0.3]),
            threshold=pick(["otsu", 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]),
        ))
    return configs


def tune(tuning_pairs, seed, n_configs=200):
    """Choose pipeline parameters that maximize pooled IoU on the tuning images.

    Stage A scores the initial mask of every upstream configuration.
    Stage B adds tensor voting (sigma 4, 8, 12) to the two best stage-A configurations and the
    paper's upstream parameters, and also chooses the stage at which the pipeline stops.
    All tuning configurations use the circular hue derivative.
    """
    rng = np.random.default_rng(seed)
    configs = random_upstream_configs(rng, n_configs)

    # Stage A
    stage_a_counts = [np.zeros(3) for _ in configs]
    for image_path, label_path in tuning_pairs:
        image = read_image(image_path)
        ground_truth = read_label(label_path)
        # Derivatives are computed once per blur level and shared by every configuration using it
        for blur in sorted({c["blur_sigma"] for c in configs}):
            dx, dy = hsv_derivatives(image, circular_hue=True, blur_sigma=blur)
            for k, c in enumerate(configs):
                if c["blur_sigma"] == blur:
                    gradient = gradient_from_derivatives(dx, dy, c["weights"])
                    initial = make_initial_mask(guided_filter(gradient, c["radius"], c["eps"]), c["threshold"])
                    stage_a_counts[k] += pixel_counts(initial > 0, ground_truth)

    stage_a_iou = [scores(*counts)["IoU"] for counts in stage_a_counts]
    ranking = sorted(range(len(configs)), key=lambda k: stage_a_iou[k], reverse=True)
    candidates = [configs[k] for k in ranking[:2]]
    if PAPER_UPSTREAM not in candidates:
        candidates.append(dict(PAPER_UPSTREAM))

    # Stage B
    stage_b_configs = [dict(c, circular_hue=True, sigma=s) for c in candidates for s in (4, 8, 12)]
    stage_b_counts = {}  # (config index, stage) -> [tp, fp, fn]
    for image_path, label_path in tuning_pairs:
        image = read_image(image_path)
        ground_truth = read_label(label_path)
        for k, c in enumerate(stage_b_configs):
            for stage, prediction in segment_stages(image, **c).items():
                key = (k, stage)
                stage_b_counts[key] = stage_b_counts.get(key, np.zeros(3)) + pixel_counts(prediction, ground_truth)

    best_k, best_stage = max(stage_b_counts, key=lambda key: scores(*stage_b_counts[key])["IoU"])
    return dict(stage_b_configs[best_k], stage=best_stage)


def test_counts(params, pairs):
    """Pooled [tp, fp, fn] of the pipeline with the given parameters over the image pairs."""
    totals = np.zeros(3, dtype=np.int64)
    for image_path, label_path in pairs:
        prediction = segment(read_image(image_path), **params)
        totals += pixel_counts(prediction, read_label(label_path))
    return totals
