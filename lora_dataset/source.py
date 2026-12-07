import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .path_utils import is_within, normalized_path


BASE_IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def supported_image_extensions():
    extensions = set(BASE_IMAGE_EXTENSIONS)
    registered = {suffix.lower() for suffix in Image.registered_extensions()}
    if ".avif" in registered:
        extensions.add(".avif")
    return extensions


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


# A mirrored twin shares its original's file but is a separate dataset item: its relative path carries this marker,
# its id and content hash are derived from the original's, and the engine flips the pixels before anything else runs.
MIRROR_MARKER = "#mirror"


def is_mirror_relative_path(relative_path):
    return str(relative_path or "").endswith(MIRROR_MARKER)


@dataclass(frozen=True)
class SourceItem:
    item_id: str
    path: Path
    relative_path: str
    content_hash: str
    size: int
    mtime_ns: int


class DatasetSource:
    def __init__(self, source_directory, recursive=True, excluded_directories=None, extensions=None, mirror=False):
        self.root = normalized_path(source_directory)
        if not self.root.is_dir():
            raise NotADirectoryError(f"Source directory does not exist: {self.root}")
        self.recursive = bool(recursive)
        self.excluded_directories = [normalized_path(path) for path in (excluded_directories or [])]
        self.extensions = {suffix.casefold() for suffix in extensions} if extensions else None
        # Image sources only: every image also yields a horizontally flipped twin, so the captioner describes each flip itself.
        self.mirror = bool(mirror) and not extensions

    def discover(self):
        iterator = self.root.rglob("*") if self.recursive else self.root.glob("*")
        extensions = self.extensions or supported_image_extensions()
        paths = []
        for path in iterator:
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            if any(is_within(path, excluded) for excluded in self.excluded_directories):
                continue
            paths.append(path.resolve(strict=False))

        items = []
        for path in sorted(paths, key=lambda value: value.relative_to(self.root).as_posix().casefold()):
            relative_path = path.relative_to(self.root).as_posix()
            identity = relative_path.casefold().encode("utf-8")
            stat = path.stat()
            content_hash = sha256_file(path)
            items.append(SourceItem(
                item_id=hashlib.sha256(identity).hexdigest()[:24],
                path=path,
                relative_path=relative_path,
                content_hash=content_hash,
                size=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            ))
            if self.mirror:
                items.append(SourceItem(
                    item_id=hashlib.sha256(identity + MIRROR_MARKER.encode("utf-8")).hexdigest()[:24],
                    path=path,
                    relative_path=relative_path + MIRROR_MARKER,
                    content_hash=hashlib.sha256((content_hash + MIRROR_MARKER).encode("utf-8")).hexdigest(),
                    size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                ))
        return items
