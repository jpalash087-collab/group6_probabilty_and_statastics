"""Download Project Gutenberg plain-text books (via GITenberg mirror) into data/."""

from pathlib import Path
import requests

BOOKS = {
    "pride_and_prejudice": "https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/master/1342-0.txt",
    "sherlock_holmes": "https://raw.githubusercontent.com/GITenberg/The-Adventures-of-Sherlock-Holmes_1661/master/1661.txt",
    "moby_dick": "https://raw.githubusercontent.com/GITenberg/Moby-Dick--or-The-Whale_2701/master/2701-0.txt",
    "alice_in_wonderland": "https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11-0.txt",
}


def download_books(data_dir: Path | None = None) -> dict[str, Path]:
    """Download each book in BOOKS if not already cached locally."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}
    headers = {"User-Agent": "NextWordPredictorEducationalProject/1.0"}
    for name, url in BOOKS.items():
        out_path = data_dir / f"{name}.txt"
        if out_path.exists() and out_path.stat().st_size > 10_000:
            print(f"[cached] {name}: {out_path.stat().st_size:,} bytes")
            saved[name] = out_path
            continue

        print(f"[downloading] {name} from {url} ...")
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        out_path.write_text(resp.text, encoding="utf-8")
        print(f"[saved] {name}: {out_path.stat().st_size:,} bytes")
        saved[name] = out_path
    return saved


if __name__ == "__main__":
    download_books()
