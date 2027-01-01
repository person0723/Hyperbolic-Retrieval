"""Optional step for populating the development cache from a fresh checkout."""

from experiments.axis_route import development
from src.corpus import encode, encoder

if __name__ == "__main__":
    texts, _ = development()
    encode(*encoder(), texts, "facets_dev_titles")
