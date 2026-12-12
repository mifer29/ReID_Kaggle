import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def read_image(path):
    with Image.open(path) as img:
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
        return img.convert("RGB")


class CommDataset(Dataset):
    """Image dataset over (img_path, pid, camid, info) items.

    relabel=True maps the (string) identities to contiguous integer labels.
    An item is mirrored when info['flip'] is set (h-flipped copies = new identities,
    variant B) or when force_flip is set (query-only flip at inference, variant B).
    """

    def __init__(self, img_items, transform=None, relabel=True, force_flip=False):
        self.img_items = img_items
        self.transform = transform
        self.relabel = relabel
        self.force_flip = force_flip
        self.pids = []
        self.pid_dict = {}
        if relabel:
            self.pids = sorted({item[1] for item in img_items}, key=str)
            self.pid_dict = {p: i for i, p in enumerate(self.pids)}

    def __len__(self):
        return len(self.img_items)

    def __getitem__(self, index):
        img_path, pid, camid, info = self.img_items[index]
        img = read_image(img_path)
        if self.force_flip != bool(info.get("flip", False)):
            img = ImageOps.mirror(img)
        if self.transform is not None:
            tf = self.transform
            if hasattr(tf, "for_class"):  # per-class input shape (INPUT.CLASS_SIZES)
                tf = tf.for_class(info.get("size_cls", info.get("cls")))
            img = tf(img)
        target = self.pid_dict[pid] if self.relabel else -1
        return {"images": img, "targets": torch.tensor(target, dtype=torch.long),
                "camid": int(camid), "index": index}

    @property
    def num_classes(self):
        return len(self.pids)
