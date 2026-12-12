"""Download and locate the ESC-50 dataset."""
from esc.config import DATA_DIR
from esc.data.download import download_dataset

def main() -> None:
    """Download the dataset and print its location."""
    print(download_dataset(DATA_DIR))


if __name__ == "__main__":
    main()
