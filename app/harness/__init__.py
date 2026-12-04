"""The harness layer: policy-driven swarm control over TinyHarness.

TinyHarness already has the agent loop, the swarm scheduler, the tool
abstraction and token accounting. This package adds only what it lacks for
this project: a control surface where the *policy* decides team size, and
deferral and cancellation under capacity pressure.
"""
