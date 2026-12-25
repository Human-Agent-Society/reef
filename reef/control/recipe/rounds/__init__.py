"""Recipe runs, round storage, access checks, round loop, training progress, and round trial worker.

``models`` holds the value types, constants, errors, and parsers for recipe runs
and rounds. ``store`` persists them in a scenario's ``recipe-runs`` store of state documents.
``access`` checks open-round tokens and stages. ``loop`` opens, advances, and
decides rounds. ``training`` tracks round training progress. ``worker`` runs
each round attempt as a Harbor trial.
"""
