"""Grouped 5-fold splits of the pooled MuralDH dataset.

Images that show the same mural are kept in the same fold:
- crops of one photo (img_N crop_r_c) form one group;
- numbered images whose consecutive IDs differ by at most MAX_ID_GAP form one group.
"""

import random
import re
from pathlib import Path

MAX_ID_GAP = 10


def list_pairs(data_root):
    """All (image path, label path) pairs from the train and test folders, sorted by file name."""
    pairs = []
    for split in ("train", "test"):
        image_dir = Path(data_root) / split / "images"
        label_dir = Path(data_root) / split / "labels"
        for image_path in sorted(image_dir.glob("*.png")):
            pairs.append((image_path, label_dir / image_path.name))
    return sorted(pairs, key=lambda pair: pair[0].name)


def make_groups(pairs, max_id_gap=MAX_ID_GAP):
    """Return a dict mapping a group name to the list of pairs in that group."""
    groups = {}
    numbered = []

    for pair in pairs:
        name = pair[0].stem
        if name.isdigit():
            numbered.append(pair)
        else:
            photo = re.match(r"(img_\d+)crop", name).group(1)
            groups.setdefault(photo, []).append(pair)

    # Walk through the numbered images in ID order and start a new group at every large gap
    numbered.sort(key=lambda pair: int(pair[0].stem))
    previous_id = None
    for pair in numbered:
        image_id = int(pair[0].stem)
        if previous_id is None or image_id - previous_id > max_id_gap:
            current_group = f"ids_from_{image_id:06d}"
            groups[current_group] = []
        groups[current_group].append(pair)
        previous_id = image_id

    return groups


def assign_folds(groups, n_folds, seed):
    """Shuffle the groups with the seed and give each one to the fold with the fewest images."""
    group_names = sorted(groups)
    random.Random(seed).shuffle(group_names)

    folds = [[] for _ in range(n_folds)]
    for name in group_names:
        smallest_fold = min(folds, key=len)
        smallest_fold.extend(groups[name])
    return folds


def rotation(folds, k):
    """Rotation k: fold k is the test fold, fold k+1 the validation fold, the rest is training."""
    n_folds = len(folds)
    test_fold = k
    validation_fold = (k + 1) % n_folds
    train = [pair for i, fold in enumerate(folds) if i not in (test_fold, validation_fold) for pair in fold]
    return train, folds[validation_fold], folds[test_fold]
