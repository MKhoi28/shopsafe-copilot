"""Step 3: load SeedingDetectorONNX + ScamDetectorONNX once at startup (lifespan), warm up,
expose predict helpers. Copy ml/src/inference.py into app/services/ml/ and pin the ML commit.
Run inference with asyncio.to_thread, never on the event loop."""
