from .fraud_filter import FraudFilterAgent
from .hospital_router import HospitalRouterAgent
from .resource_agent import ResourceAgent

# TriageAgent requires torch/transformers (GPU); import lazily
def __getattr__(name):
    if name == "TriageAgent":
        from .triage_agent import TriageAgent
        return TriageAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
