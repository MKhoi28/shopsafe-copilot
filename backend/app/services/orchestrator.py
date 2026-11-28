"""Step 6: run Security Engine + ML (Tier 1), fuse, optionally call the LLM, assemble the response.
Pipeline: validate -> normalize -> [security (sync) + ML (to_thread)] -> fusion -> explanation -> response."""
