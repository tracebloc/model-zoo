"""Send a request and refuse a redirect answer, for the tools that send a token.

A redirect answer raises ``HTTPError`` with its own status, like any other
status that is not a success, and no second request is sent. Standard library only.
"""

from __future__ import annotations

import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_url(request: urllib.request.Request, timeout: float):
    """``urllib.request.urlopen``, except that a redirect answer is an error."""
    return urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout)
