"""Command-line entry points for warpkit (the ``wk-*`` tools).

Each public module in this package implements one ``wk-*`` CLI and a typed
Python function that mirrors it (re-exported from :mod:`warpkit.api`).
Private modules hold helpers shared between the scripts.
"""

# set a default epilog signature
epilog = "Vahdeta Suljic <suljic@wustl.edu>, Andrew Van <vanandrew77@gmail.com>"
