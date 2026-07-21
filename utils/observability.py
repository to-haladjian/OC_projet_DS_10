# utils/observability.py
"""Pydantic Logfire setup for the whole RAG stack.

One call to setup_observability() gives step-by-step traces of the chain:
- manual spans around retrieval and generation (see rag_chain.py)
- automatic instrumentation of every Pydantic AI agent run (LLM calls,
  retries, structured-output validation)
- automatic instrumentation of Pydantic model validations (the pipeline gates)

Works without any account: spans are printed to the console and simply not
exported. If LOGFIRE_TOKEN is set (free-tier account), the same traces appear
in the Logfire web UI.
"""
import os

import logfire

_configured = False


def setup_observability(service_name: str = "sportsee-rag") -> None:
    """Configure Logfire once per process. Safe to call multiple times."""
    global _configured
    if _configured:
        return

    logfire.configure(
        service_name=service_name,
        # Export only when a token exists; otherwise stay fully local (free)
        send_to_logfire="if-token-present",
        # Console tracing can be silenced with LOGFIRE_CONSOLE=0
        console=False if os.getenv("LOGFIRE_CONSOLE", "1") == "0" else logfire.ConsoleOptions(min_log_level="info"),
    )
    # Trace every Pydantic AI agent run (LLM requests, retries, output schema)
    logfire.instrument_pydantic_ai()
    # Trace Pydantic validations at the pipeline boundaries. record="failure"
    # only: indexing validates hundreds of chunks, and tracing every success
    # would bury the pipeline spans under one span per chunk. Rejections are
    # what we actually need to see.
    logfire.instrument_pydantic(record="failure")
    _configured = True
    logfire.info("Logfire observability configured", service_name=service_name)
