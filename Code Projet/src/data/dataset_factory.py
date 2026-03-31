from src.data.base_dataset import BaseDataset


def get_dataset(name: str, data_dir: str = "data/") -> BaseDataset:
    """
    Return a dataset instance by name.
    To add a new dataset: implement BaseDataset and register it here.
    """
    if name == "msmarco":
        from src.data.loaders.msmarco_loader import MSMarcoLoader
        return MSMarcoLoader(data_dir=data_dir)

    # Generic BEIR loader for any other dataset present in data_dir/<name>/
    from src.data.loaders.beir_loader import BEIRLoader
    return BEIRLoader(name=name, data_dir=data_dir)
