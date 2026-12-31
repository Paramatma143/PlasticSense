"""Create the customer-portal demo account explicitly.

Run:
    .venv/bin/python -m plasticsense.portal.seed_demo

This is the only place that creates the demo login. There is no hidden
authentication bypass. The demo deposits are labelled ``is_demo`` and never
appear in the machine's real processing ledger.
"""

from __future__ import annotations

import json

from plasticsense.config import (
    DEMO_CUSTOMER_NAME,
    DEMO_CUSTOMER_PASSWORD,
    DEMO_CUSTOMER_PHONE,
    REDEMPTION_THRESHOLD_POINTS,
    REDEMPTION_VALUE_RUPEES,
)
from plasticsense.services.customer_rewards import CustomerRewardsService


def main() -> None:
    service = CustomerRewardsService()
    result = service.seed_demo_customer()
    summary = service.get_summary(result["customer"]["customer_id"])
    print(
        json.dumps(
            {
                "created": result["created"],
                "phone": DEMO_CUSTOMER_PHONE,
                "name": DEMO_CUSTOMER_NAME,
                "password": DEMO_CUSTOMER_PASSWORD,
                "points": summary["points"],
                "redemption_threshold": REDEMPTION_THRESHOLD_POINTS,
                "redemption_value_rupees": REDEMPTION_VALUE_RUPEES,
                "deposits": len(summary["deposits"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
