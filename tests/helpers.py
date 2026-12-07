"""Shared test helpers."""

TRUSTED = {
    "architecture": 0.50, "security_review": 0.55, "code_debugging": 0.65, "code_generation": 0.75, "planning": 0.60,
    "code_explanation": 0.85, "log_analysis": 0.90, "summarization": 0.92, "classification": 0.90,
    "documentation": 0.88, "retrieval": 0.93, "data_extraction": 0.96, "general_reasoning": 0.70,
}


def trust_local(registry):
    """Pretend the local model is strong, to test local-first behaviour
    independently of the measured scores shipped in models.yaml."""
    registry._capability_matrix["local-coder"] = dict(TRUSTED)
    return registry
