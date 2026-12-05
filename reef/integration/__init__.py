"""Code for an outside service that more than one Reef package uses.

A client of an outside service usually lives in the one package that uses it, for example Slime in
``reef.train.slime_backend`` and SGLang in ``reef.inference.engines.sglang``. When two packages of a higher layer use the same
service, the code that they share is here, so that neither package imports the other.

``tinker`` holds the Tinker code that Tinker training (``reef.train.tinker_backend``) and Tinker serving
(``reef.inference.tinker``) share.
"""
