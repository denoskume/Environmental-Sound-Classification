from esc.config import DATA_DIR
from esc.data.download import download_dataset

if __name__ == "__main__":
    print(download_dataset(DATA_DIR))
