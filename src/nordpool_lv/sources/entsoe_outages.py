"""Optional ENTSO-E unavailability hook (only active when ENTSO_E_API_KEY is configured)."""

import logging
import os

logger = logging.getLogger(__name__)


def has_entsoe_key() -> bool:
    """Return True if optional ENTSO_E_API_KEY environment variable is set."""
    return bool(os.getenv("ENTSO_E_API_KEY", "").strip())


def log_entsoe_status() -> None:
    """Log whether optional ENTSO-E outage enrichment is configured."""
    if has_entsoe_key():
        logger.info("ENTSO_E_API_KEY detected (optional planned outage hook available)")
    else:
        logger.debug("ENTSO_E_API_KEY not set; using keyless JAO + Energy-Charts data sources")
