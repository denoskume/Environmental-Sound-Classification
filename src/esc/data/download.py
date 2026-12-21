"""ESC-50 acquisition and archive extraction.

Problem
-------
Obtain the recordings without committing a large audio archive or overwriting
local data.

Approach
--------
Download to a temporary directory, check archive member paths and move the
extracted dataset into place only after verifying metadata.

Workflow
--------
Reuse a complete local directory, otherwise download, validate paths, extract
and return the dataset root.
"""
from pathlib import Path
import tempfile
import urllib.request
import zipfile

from esc.config import ESC50_URL


def download_dataset(directory: Path) -> Path:
    """Locate or download the ESC-50 dataset.

    Parameters
    ----------
    directory : Path
        Parent directory for the extracted dataset.

    Returns
    -------
    Path
        Root containing the audio and metadata directories.

    Raises
    ------
    FileExistsError
        If an incomplete dataset already occupies the destination.
    ValueError
        If an archive member escapes the extraction root or metadata is missing.
    """
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "ESC-50-master"
    if (target / "meta/esc50.csv").is_file() and (target / "audio").is_dir():
        return target
    if target.exists():
        raise FileExistsError(f"Incomplete dataset: {target}")
    # Do not expose a partially extracted dataset to the loader.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        tmp = Path(tmp)
        archive = tmp / "ESC50.zip"
        urllib.request.urlretrieve(ESC50_URL, archive)
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                path = (tmp / item.filename).resolve()
                if not path.is_relative_to(tmp.resolve()):
                    raise ValueError("Unsafe archive member")
            z.extractall(tmp)
        extracted = tmp / target.name
        if not (extracted / "meta/esc50.csv").is_file():
            raise ValueError("ESC-50 metadata is missing")
        extracted.rename(target)
    return target
