"""Small, non-secret stage diagnostics for research failures."""
import json


def error_label(exc):
    """Do not log raw provider bodies, prompts, headers or credentials."""
    label = type(exc).__name__
    status = getattr(exc, 'status_code', None)
    if isinstance(status, int):
        label += f' (HTTP {status})'
    if type(exc).__name__ in ('TokenBudgetError', 'DailyQuotaError', 'RateLimitCooldownError'):
        label += ': ' + str(exc)
    if isinstance(exc, json.JSONDecodeError):
        label += f' (invalid JSON at line {exc.lineno}, column {exc.colno})'
    elif isinstance(exc, RuntimeError) and str(exc).startswith(('Incomplete LLM response:', 'Empty LLM response')):
        label += ': ' + str(exc)
    return label


def validation_label(exc):
    # Only use for exceptions from our own JSON/shape validators, never APIs.
    if type(exc) is ValueError:
        return str(exc)[:200]
    return error_label(exc)
