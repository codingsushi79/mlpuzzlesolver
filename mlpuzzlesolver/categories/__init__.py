"""Universal puzzle category handlers."""

from mlpuzzlesolver.categories.base import CategoryHandler
from mlpuzzlesolver.categories.registry import get_category_handler, infer_category, list_categories

__all__ = ["CategoryHandler", "get_category_handler", "infer_category", "list_categories"]
