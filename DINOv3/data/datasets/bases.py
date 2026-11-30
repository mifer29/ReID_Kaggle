"""Shared helpers for the dataset readers.

Every dataset exposes three lists (train, query, gallery) of items
    (img_path, pid, camid, info)
pid   : identity label. Training data uses namespaced strings ('URVAM_680', 'UrbAM_train_12', ...)
        so that identities of different datasets / splits never collide; -1 for unlabelled images.
camid : integer camera id ('c004' -> 4)
info  : dict with at least 'cls' (object class name or None)
"""
import csv
import logging
import os.path as osp
import re
import xml.etree.ElementTree as ET
from collections import Counter

from utils.logger import LOGGER_NAME

ID_COLUMNS = ("objectID", "ObjectID", "objectId", "Corresponding Indexes", "object",
              "vehicleID", "pid", "ID", "id")
CAM_COLUMNS = ("cameraID", "CameraID", "camID", "camera", "cam")
IMG_COLUMNS = ("imageName", "ImageName", "image", "filename", "name")
CLS_COLUMNS = ("Class", "class", "category")


def parse_camid(value):
    digits = re.sub(r"\D", "", str(value))
    return int(digits) if digits else 0


def normalize_pid(value):
    s = str(value).strip()
    if re.fullmatch(r"-?\d+", s):
        return str(int(s))  # '0680' and '680' are the same identity
    return s


def find_column(fieldnames, candidates):
    lower = {f.strip().lower(): f for f in fieldnames}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = [h.strip() for h in (reader.fieldnames or [])]
        rows = [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in reader]
    return rows, fields


def read_xml_items(path):
    """Attributes of every XML element that has an 'imageName' attribute (VeRi-style label files)."""
    with open(path, "rb") as f:
        raw = f.read()
    m = re.match(rb"\s*<\?xml[^>]*encoding=[\"']([A-Za-z0-9_\-]+)[\"']", raw)
    enc = m.group(1).decode() if m else "utf-8"
    try:
        text = raw.decode(enc)
    except (LookupError, UnicodeDecodeError):
        text = raw.decode("utf-8", errors="replace")
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text)  # let ElementTree parse the decoded str
    root = ET.fromstring(text)
    return [dict(el.attrib) for el in root.iter() if "imageName" in el.attrib]


def _record(name, pid, cam, cls):
    pid = normalize_pid(pid) if pid not in (None, "") else None
    return dict(name=name, pid=pid, camid=parse_camid(cam) if cam not in (None, "") else 0,
                cls=cls if cls else None)


def _records_from_csv(path):
    rows, fields = read_csv_rows(path)
    img = find_column(fields, IMG_COLUMNS)
    if img is None:
        raise RuntimeError("No image-name column in {} (header: {})".format(path, fields))
    pid, cam, cls = (find_column(fields, c) for c in (ID_COLUMNS, CAM_COLUMNS, CLS_COLUMNS))
    return [_record(r[img], r[pid] if pid else None, r[cam] if cam else None, r[cls] if cls else None)
            for r in rows]


def _records_from_xml(path):
    out = []
    for a in read_xml_items(path):
        pid, cam, cls = (find_column(a.keys(), c) for c in (ID_COLUMNS, CAM_COLUMNS, CLS_COLUMNS))
        out.append(_record(a["imageName"], a[pid] if pid else None, a[cam] if cam else None,
                           a[cls] if cls else None))
    return out


def read_split_annotations(root, split, require_ids):
    """Annotations of one split, from <split>_classes.csv, <split>.csv or <split>_label.xml.

    The first file that has identity labels gives the image list (in file order); class
    labels missing there are filled in from any other file of the split.
    Returns (records, path) with records = [dict(name, pid, camid, cls), ...].
    """
    sources = []
    for fn in ("{}_classes.csv", "{}.csv"):
        p = osp.join(root, fn.format(split))
        if osp.isfile(p):
            sources.append((p, _records_from_csv(p)))
    for fn in ("{}_label.xml", "{}.xml"):
        p = osp.join(root, fn.format(split))
        if osp.isfile(p):
            sources.append((p, _records_from_xml(p)))
    if not sources:
        raise RuntimeError("No annotation file for split '{s}' in '{r}' (looked for {s}_classes.csv, "
                           "{s}.csv, {s}_label.xml)".format(s=split, r=root))

    with_ids = [s for s in sources if s[1] and all(r["pid"] is not None for r in s[1])]
    if require_ids and not with_ids:
        raise RuntimeError("No identity labels for split '{}' in {} (expected a column / attribute "
                           "named one of {})".format(split, [p for p, _ in sources], ID_COLUMNS))
    path, records = with_ids[0] if with_ids else sources[0]
    if any(r["cls"] is None for r in records):
        for _, other in sources:
            cls_map = {r["name"]: r["cls"] for r in other if r["cls"] is not None}
            for r in records:
                if r["cls"] is None:
                    r["cls"] = cls_map.get(r["name"])
    return records, path


def resolve_image_dir(root, split, sample_name=None):
    """Image folder of a split (also handles the nested layout of the raw Kaggle zip)."""
    candidates = ["image_{}".format(split), osp.join("image_{}".format(split), "image_{}".format(split)),
                  "images_{}".format(split), split]
    existing = [osp.join(root, c) for c in candidates if osp.isdir(osp.join(root, c))]
    if sample_name is not None:
        for d in existing:
            if osp.exists(osp.join(d, sample_name)):
                return d
    if existing:
        return existing[0]
    raise RuntimeError("Image folder of split '{}' not found in '{}' (tried {})".format(split, root, candidates))


def check_root(root, dataset_name, hint):
    if not root or not osp.isdir(root):
        raise RuntimeError("{}: folder '{}' not found. {}".format(dataset_name, root, hint))


class ImageDataset(object):
    """Container for train / query / gallery item lists."""

    def __init__(self, train=None, query=None, gallery=None, **kwargs):
        self.train = list(train or [])
        self.query = list(query or [])
        self.gallery = list(gallery or [])

    @staticmethod
    def _stats(items):
        return len({it[1] for it in items}), len(items), len({it[2] for it in items})

    @staticmethod
    def _classes(items):
        c = Counter(str(it[3].get("cls")) for it in items)
        return ", ".join("{}:{}".format(k, v) for k, v in sorted(c.items()))

    def show_train(self):
        logger = logging.getLogger(LOGGER_NAME)
        n_ids, n_img, n_cam = self._stats(self.train)
        logger.info("=> Loaded {} (train)".format(self.__class__.__name__))
        logger.info("  subset   | # ids | # images | # cameras")
        logger.info("  train    | {:5d} | {:8d} | {:9d}".format(n_ids, n_img, n_cam))
        logger.info("  classes  | {}".format(self._classes(self.train)))

    def show_test(self):
        logger = logging.getLogger(LOGGER_NAME)
        logger.info("=> Loaded {} (query / gallery)".format(self.__class__.__name__))
        logger.info("  subset   | # ids | # images | # cameras")
        for name, items in (("query", self.query), ("gallery", self.gallery)):
            n_ids, n_img, n_cam = self._stats(items)
            logger.info("  {:8s} | {:5d} | {:8d} | {:9d}".format(name, n_ids, n_img, n_cam))
        logger.info("  query classes   | {}".format(self._classes(self.query)))
        logger.info("  gallery classes | {}".format(self._classes(self.gallery)))
