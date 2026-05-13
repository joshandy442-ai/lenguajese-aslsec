import numpy as np


SEQUENCE_LENGTH = 15
POINT_COUNT = 21
FEATURE_SIZE = POINT_COUNT * 2  # 42 (x, y) — base features for storage
NUM_EXTRA_FEATURES = 15
TOTAL_FEATURE_SIZE = FEATURE_SIZE + NUM_EXTRA_FEATURES
MODEL_FEATURE_SIZE = TOTAL_FEATURE_SIZE * 2
MIN_SCALE = 1e-6

# Indices of key landmarks
_TIP_IDX = np.array([4, 8, 12, 16, 20])
_CURL_PAIRS = [(8, 5), (12, 9), (16, 13), (20, 17)]


def _normalize_points(points):
    points = np.asarray(points, dtype=np.float32).reshape(POINT_COUNT, 2)
    points = points - points[0]
    scale = np.max(np.linalg.norm(points, axis=1))
    if not np.isfinite(scale) or scale < MIN_SCALE:
        scale = 1.0
    return (points / scale).reshape(FEATURE_SIZE)


def landmarks_to_features(hand_landmarks):
    points = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
    return _normalize_points(points)


def compute_extra_features(flat_42):
    """Rotation-invariant features to help discriminate confusable letters (U/R, M/N, ...)."""
    pts = np.asarray(flat_42, dtype=np.float32).reshape(POINT_COUNT, 2)
    tips = pts[_TIP_IDX]
    extra = []
    # 10 inter-fingertip distances
    for i in range(5):
        for j in range(i + 1, 5):
            extra.append(np.linalg.norm(tips[i] - tips[j]))
    # 4 finger curls (tip-to-MCP) — index, middle, ring, pinky
    for tip, mcp in _CURL_PAIRS:
        extra.append(np.linalg.norm(pts[tip] - pts[mcp]))
    # 1 x-difference index vs middle tip — directly captures crossing
    extra.append(pts[8, 0] - pts[12, 0])
    return np.array(extra, dtype=np.float32)


def landmarks_to_features_full(hand_landmarks):
    """Returns concatenated base (42) + extra (15) = 57 features for inference."""
    base = landmarks_to_features(hand_landmarks)
    extra = compute_extra_features(base)
    return np.concatenate([base, extra])


def add_total_features(seq_42):
    """Convert (frames, 42) base sequence to (frames, 57) total sequence."""
    seq_42 = np.asarray(seq_42, dtype=np.float32)
    out = np.zeros((len(seq_42), TOTAL_FEATURE_SIZE), dtype=np.float32)
    for i in range(len(seq_42)):
        out[i, :FEATURE_SIZE] = seq_42[i]
        out[i, FEATURE_SIZE:] = compute_extra_features(seq_42[i])
    return out


def add_motion_features_total(seq_total):
    """Add velocity features without re-normalizing.  (N,57) -> (N,114)."""
    seq = np.asarray(seq_total, dtype=np.float32)
    velocity = np.zeros_like(seq)
    velocity[1:] = seq[1:] - seq[:-1]
    return np.concatenate([seq, velocity], axis=1).astype(np.float32)


def normalize_features(features):
    arr = np.asarray(features, dtype=np.float32)
    original_shape = arr.shape

    if arr.ndim == 1:
        if arr.size != FEATURE_SIZE:
            raise ValueError(f"Expected {FEATURE_SIZE} features, got {arr.size}")
        return _normalize_points(arr.reshape(POINT_COUNT, 2))

    if arr.ndim == 2:
        if arr.shape[1] != FEATURE_SIZE:
            raise ValueError(f"Expected feature size {FEATURE_SIZE}, got {arr.shape[1]}")
        return np.stack([_normalize_points(frame.reshape(POINT_COUNT, 2)) for frame in arr])

    raise ValueError(f"Unsupported landmark shape: {original_shape}")


def to_fixed_sequence(sequence, length=SEQUENCE_LENGTH):
    seq = normalize_features(sequence)
    if seq.ndim != 2:
        raise ValueError("A sequence must have shape (frames, features)")

    if len(seq) == length:
        return seq.astype(np.float32)

    if len(seq) == 0:
        raise ValueError("Empty sequence")

    if len(seq) == 1:
        return np.repeat(seq, length, axis=0).astype(np.float32)

    old_idx = np.linspace(0, len(seq) - 1, num=len(seq))
    new_idx = np.linspace(0, len(seq) - 1, num=length)
    fixed = np.empty((length, seq.shape[1]), dtype=np.float32)
    for col in range(seq.shape[1]):
        fixed[:, col] = np.interp(new_idx, old_idx, seq[:, col])
    return fixed


def static_to_sequence(features, length=SEQUENCE_LENGTH):
    frame = normalize_features(features)
    return np.repeat(frame[np.newaxis, :], length, axis=0).astype(np.float32)


def add_motion_features(sequence):
    seq = to_fixed_sequence(sequence)
    velocity = np.zeros_like(seq, dtype=np.float32)
    velocity[1:] = seq[1:] - seq[:-1]
    return np.concatenate([seq, velocity], axis=1).astype(np.float32)


def motion_energy(sequence):
    seq = to_fixed_sequence(sequence)
    velocity = np.diff(seq, axis=0)
    if len(velocity) == 0:
        return 0.0
    return float(np.mean(np.linalg.norm(velocity, axis=1)))
