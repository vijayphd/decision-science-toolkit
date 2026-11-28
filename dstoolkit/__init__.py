"""Small, readable implementations of classic decision-science methods for teaching."""
from .ahp import ahp
from .decision_tree import rollback
from .queueing import mm1, mmc, staffing_table
from .topsis import topsis
from .transport import assignment, transportation
from .uncertainty import decision_criteria, evpi

__all__ = ["ahp", "topsis", "decision_criteria", "evpi", "rollback", "mm1", "mmc",
           "staffing_table", "transportation", "assignment"]
__version__ = "0.1.0"
