"""Print a non-secret configuration summary for local diagnostics.

Run the user interface with ``streamlit run app.py``.
"""

from __future__ import annotations

from config import ConfigError, load_settings


def main() -> None:
    print("Talent Market Scout configuration check")
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration: {exc}")
        return
    summary = settings.public_summary()
    print(
        "Configuration loaded. Models: "
        f"clarification={summary['clarification_model']}, "
        f"report={summary['report_model']}"
    )
    print(
        "Limits: "
        f"min postings={summary['search_min_postings']}, "
        f"target={summary['search_target_postings']}, "
        f"broaden max={summary['search_broaden_max']}, "
        f"llm batch={summary['llm_batch_size']}"
    )


if __name__ == "__main__":
    main()
