from pathlib import Path
import re


def create_output_dir(description, root="log"):
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", description).strip("_").lower()
    if not slug:
        slug = "run"

    output_dir = Path(root) / f"test_{slug}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
