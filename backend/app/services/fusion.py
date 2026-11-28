"""Step 5: combine ML probabilities + security signals into score / overall_status / soft_shield.
Rules: LLM never decides the score. Official-domain cap applies ONLY to the phishing score,
never to review or price scores (a real shopee.vn page can still have seeded reviews)."""
