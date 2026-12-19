"""Optional download of the original BeyondArena artifacts, preserving splits."""
import argparse
from huggingface_hub import snapshot_download

REVISION = "2ecfe882ccfb814fc27c4de10a64ceefd5d7655c"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Download all tasks (~11 GB)")
    args = parser.parse_args()
    patterns = None if args.all else ["*.md", "*.json", "*.csv", "airfoil_self_noise/*", "blood_transfusion/*"]
    print(snapshot_download("TabArena/BeyondArena", repo_type="dataset", revision=REVISION,
                            allow_patterns=patterns, local_dir="data/beyondarena"))
