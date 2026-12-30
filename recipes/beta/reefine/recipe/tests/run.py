#!/usr/bin/env python3
"""Decide the round as ``src`` did: serve the harness that it proposed, or none, with its reason.

A round without tests keeps no reason. With these, ``reef recipe status SCENARIO RUN_ID`` says for each round what
became of the request: ``reason`` in words, and ``feedback`` as fields, which are empty while no request ended.
"""

from reef_client.recipe import Reef

reef = Reef.from_env()
candidates = reef.round_record()["candidates"]
reef.decide(
    activate=candidates[-1] if candidates else None, reason=reef.state.get("reason"), feedback=reef.state.get("ended")
)
