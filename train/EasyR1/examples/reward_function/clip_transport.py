"""Local, lossless RGB transport between the reward actor and its CLIP worker."""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from PIL import Image


_ROOT = Path("/dev/shm")


@contextmanager
def shared_rgb(pairs):
    """Keep the backing file alive until the synchronous worker reply."""
    # Hold references through the RPC. Pixel identity is never inferred from names or sizes.
    unique = {id(im): im for pair in pairs for im in pair}
    nbytes = sum(3 * im.width * im.height for im in unique.values())
    if not _ROOT.is_dir() or nbytes + (2 << 30) > shutil.disk_usage(_ROOT).free:
        yield None
        return
    indices = {ident: i for i, ident in enumerate(unique)}
    with tempfile.TemporaryDirectory(dir=_ROOT, prefix="clip-rgb-") as directory:
        with (Path(directory) / "pixels").open("xb") as f:
            for im in unique.values():
                rgb = im if im.mode == "RGB" else im.convert("RGB")
                f.write(rgb.tobytes())
            if f.tell() != nbytes:
                raise RuntimeError("RGB length mismatch")
        yield {
            "directory": Path(directory).name,
            "sizes": [im.size for im in unique.values()],
            "indices": [[indices[id(im)] for im in pair] for pair in pairs],
        }


def read_shared_rgb(message):
    """Restore original pair order, including duplicate references and mixed dimensions."""
    name = message["directory"]
    if not re.fullmatch(r"clip-rgb-[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid shared image directory")
    directory = _ROOT / name
    if directory.is_symlink() or directory.stat().st_uid != os.getuid():
        raise ValueError("Unexpected shared image owner")
    sizes = message["sizes"]
    if any(type(x) is not int or x <= 0 for wh in sizes for x in wh):
        raise ValueError("Invalid RGB dimensions")
    images = []
    with os.fdopen(os.open(directory / "pixels", os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        if sum(3 * w * h for w, h in sizes) != os.fstat(f.fileno()).st_size:
            raise ValueError("Incomplete RGB transfer")
        for w, h in sizes:
            images.append(Image.frombytes("RGB", (w, h), f.read(3 * w * h)))
    if any(type(i) is not int or not 0 <= i < len(images) for pair in message["indices"] for i in pair):
        raise ValueError("Invalid RGB pair index")
    return [(images[a], images[b]) for a, b in message["indices"]]
