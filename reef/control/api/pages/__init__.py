"""The HTML pages of the harness: one page per catalog step and one per filed harness request.

- ``artifact`` builds the page of a catalog step (``GET /reef/harness/artifacts/{step}/page``).
- ``request`` builds the page of a filed request (``GET /reef/harness/requests/{record_id}/page``).
- ``layout`` holds what both pages share: the document wrapper, the design tokens and the status vocabulary.

Import each module directly; this package exports nothing.
"""
