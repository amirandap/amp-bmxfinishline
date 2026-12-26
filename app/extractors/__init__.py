"""Ways of getting candidate photos: one per participant at the line.

``photos`` reads pictures that already exist, ``video`` finds them in a clip or a stream.
Both hand ``(Candidate, [Frame])`` pairs to ``app.core``, which reads the plates and stores
the arrivals.  ``app.core`` doesn't depend on how a candidate was found.
"""
