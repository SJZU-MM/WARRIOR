"""Load the experiment-specific modules alongside the shared implementation."""
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
