"""Инструменты данных; тяжёлый менеджер датасетов загружается только по запросу."""
from importlib.util import find_spec

# Portable CFG/CSV distributions intentionally omit the project dataset manager.
__all__ = (["DatasetManager", "initialize_datasets"]
           if find_spec(f"{__name__}.dataset_manager") is not None else [])


def __getattr__(name):
    """Сохранить прежние импорты без зависимостей менеджера при простом поиске."""
    if name in __all__:
        from .dataset_manager import DatasetManager, initialize_datasets
        return {'DatasetManager':DatasetManager,'initialize_datasets':initialize_datasets}[name]
    raise AttributeError(name)
