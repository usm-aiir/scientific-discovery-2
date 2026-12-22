"""Download the pinned version of the Gemma-4-E4B chat model for the rewrite experiment.

The experiment loads the downloaded folder through llm.py. Download once before the first run
(about 16 GB, no GPU needed):

    python -m router.rewrite.gemma --download
"""

import argparse
from pathlib import Path

from router.routing.data import write_json
from shared.downloads import file_sha256

MODEL_ID = "google/gemma-4-E4B-it"
REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "model" / "gemma-4-E4B-it"


def download(path=DEFAULT_PATH):
    """Fetch the pinned files and record the revision and weight hash in prepared.json."""
    from huggingface_hub import snapshot_download

    path = Path(path)
    snapshot_download(
        MODEL_ID,
        revision=REVISION,
        local_dir=path,
        allow_patterns=["*.json", "*.jinja", "*.safetensors"],
    )
    write_json(
        path / "prepared.json",
        {
            "model": MODEL_ID,
            "revision": REVISION,
            "weights_sha256": file_sha256(path / "model.safetensors"),
        },
    )
    print(f"Downloaded {MODEL_ID}@{REVISION[:12]} to {path} (no GPU used)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download the pinned Gemma without using a GPU."
    )
    parser.add_argument("--download", action="store_true", required=True)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    download(parser.parse_args(argv).path)


if __name__ == "__main__":
    main()
