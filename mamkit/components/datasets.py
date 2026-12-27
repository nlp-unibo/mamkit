"""Datasets whose samples hold one side or two sides named ``a`` and ``b``."""

from typing import Callable, Dict, List, Optional

from torch.utils.data import Dataset


def sides(tree: Dict) -> List[Dict]:
    """The sides of a sample tree: ``a`` and ``b`` for a pair, else the tree."""
    return [tree["a"], tree["b"]] if "a" in tree else [tree]


def map_sides(function: Callable[[Dict], Dict], tree: Dict) -> Dict:
    """``function`` applied to each side of a pair, or to the tree of one sample."""
    if "a" in tree:
        return {side: function(tree[side]) for side in ("a", "b")}
    return function(tree)


def item(tree: Dict, index: int) -> Dict:
    """The element ``index`` of every list in a nested dictionary of lists."""
    return {
        key: item(value, index) if isinstance(value, dict) else value[index]
        for key, value in tree.items()
    }


class MAMDataset(Dataset):
    """Columns of inputs per modality, with one label per sample.

    ``inputs`` maps each modality to a list, such as
    ``{"text": [...], "audio": [...]}``. A pair dataset maps ``a`` and ``b`` to
    such dictionaries. ``context`` has the same layout and holds the context of
    each input. A sample then holds the context of its input, or of the input of
    each side, under ``"context"``. ``rows`` holds the position of each sample in
    the ``data`` of its loader.
    """

    def __init__(
        self,
        inputs: Dict,
        labels: List,
        context: Optional[Dict] = None,
        rows: Optional[List[int]] = None,
    ):
        self.inputs = inputs
        self.labels = list(labels)
        self.context = context
        self.rows = rows

    def __getitem__(self, index: int):
        sample = item(self.inputs, index)
        if self.context is not None:
            contexts = sides(item(self.context, index))
            for side, context in zip(sides(sample), contexts):
                side["context"] = context
        return sample, self.labels[index]

    def __len__(self) -> int:
        return len(self.labels)
