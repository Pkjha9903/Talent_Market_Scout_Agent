"""Entry point for the Phase 2 scaffold.

Builds a sample hiring request and starting state, then loads settings when
credentials are present. It does not compile the graph or call an API.
"""

from __future__ import annotations

from config import ConfigError, load_settings
from graph.state import initial_state
from models import HiringRequest


def main() -> None:
    request = HiringRequest(
        role="Data Analyst",
        location="Bangalore",
        raw_text="Data Analyst, Bangalore",
    )
    state = initial_state(request)
    print("Talent Market Scout scaffold")
    print(f"Raw request: {state['raw_request']}")
    print(f"Role: {state['role']}")
    print(f"Location: {state['location']}")
    print(f"State fields: {', '.join(sorted(state))}")
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration: {exc}")
        return
    summary = settings.public_summary()
    print(f"Configuration loaded. Model: {summary['openai_model']}")
    print(
        "Limits: "
        f"min postings={summary['search_min_postings']}, "
        f"target={summary['search_target_postings']}, "
        f"broaden max={summary['search_broaden_max']}, "
        f"llm batch={summary['llm_batch_size']}"
    )


if __name__ == "__main__":
    main()
