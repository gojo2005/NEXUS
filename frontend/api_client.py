"""HTTP-only interface to NEXUS. POST requests are never replayed."""

from collections.abc import Iterator
from urllib.parse import quote

import httpx

from frontend.config import BACKEND, REMOTE, PROCESS_TIMEOUT, STREAM_TIMEOUT, TIMEOUT, base_url
from frontend.sse_client import APIError, parse_events


def segment(identifier: str) -> str:
    if not identifier or identifier in {".", ".."}:
        raise APIError("Select a valid record.")
    return quote(identifier, safe="")


def check(response: httpx.Response) -> None:
    if response.is_success:
        return
    messages = {
        401: "Access denied. Check your NEXUS access token.",
        502: "Backend starting or unavailable. Wait a minute and check history before retrying.",
        503: "Backend unavailable. Wait a minute and check history before retrying.",
        504: "Backend timed out. Check history before resubmitting.",
        400: "Check the file type and request values.",
        404: "Record not found. Refresh the list to see available records.",
        409: "Action unavailable. Check the run status or remove workspace documents first.",
        413: "Upload exceeds the backend size limit.",
        422: "Check your query length, workspace and options.",
        500: "The backend could not complete this operation. Check its status and research history."
    }
    raise APIError(messages.get(response.status_code, f"Request failed (HTTP {response.status_code})."))


class API:
    def __init__(self, url: str, token: str = ""):
        self.url = base_url(url)
        self.headers = {}
        if token:
            if self.url != base_url(BACKEND) or (REMOTE and not self.url.startswith("https://")):
                raise APIError("Access requires the configured secure backend.")
            if not token.isascii() or not token.isprintable():
                raise APIError("Invalid access token.")
            self.headers["Authorization"] = f"Bearer {token}"

    def _request(self, method, path, *, binary=False, timeout=TIMEOUT, **kwargs):
        try:
            response = httpx.request(
                method, self.url + path, timeout=timeout, headers=self.headers, trust_env=False, **kwargs
            )
            check(response)
            if binary:
                return response.content
            if response.status_code != 204:
                return response.json()
        except httpx.TimeoutException:
            raise APIError("Request timed out. Check history before repeating a submission.") from None
        except httpx.HTTPError:
            raise APIError("Cannot reach NEXUS. Check the backend URL in Settings.") from None
        except ValueError:
            raise APIError("The backend returned an unreadable response.") from None

    def health(self):
        return self._request("GET", "/health", timeout=TIMEOUT if REMOTE else 3)

    def research(self, payload):
        return self._request("POST", "/research", json=payload, timeout=PROCESS_TIMEOUT)

    def stream(self, payload: dict) -> Iterator[dict]:
        try:
            with httpx.stream(
                "POST", self.url + "/research/stream", json=payload, trust_env=False,
                timeout=STREAM_TIMEOUT, headers={**self.headers, "Accept": "text/event-stream"}
            ) as response:
                check(response)
                if not response.headers.get("content-type", "").startswith("text/event-stream"):
                    raise APIError("The backend returned an unexpected stream format.")
                yield from parse_events(response.iter_lines())
        except httpx.HTTPError:
            raise APIError("Stream disconnected. Check the library before submitting again.") from None

    def workspaces(self):
        items = []
        while True:
            batch = self._request("GET", "/workspaces", params={"limit": 100, "offset": len(items)})
            items.extend(batch)
            if len(batch) < 100:
                return items

    def workspace(self, uid):
        return self._request("GET", "/workspaces/" + segment(uid))

    def save_workspace(self, name, description, uid=None):
        path = "/workspaces" + ("/" + segment(uid) if uid else "")
        return self._request("PATCH" if uid else "POST", path,
                             json={"name": name.strip(), "description": description})

    def delete_workspace(self, uid):
        return self._request("DELETE", "/workspaces/" + segment(uid))

    def documents(self, uid):
        return self._request("GET", "/documents/" + segment(uid))

    def upload(self, uid, file, ocr, vision):
        return self._request(
            "POST", "/documents/upload", timeout=PROCESS_TIMEOUT,
            data={"workspace_id": uid, "enable_ocr": ocr, "enable_vision": vision},
            files={"file": (file.name, file, "application/pdf")}
        )

    def delete_document(self, uid):
        return self._request("DELETE", "/documents/" + segment(uid))

    def retrieve(self, uid, query, top_k, rerank, expand):
        return self._request("POST", "/documents/retrieve", timeout=PROCESS_TIMEOUT, json={
            "workspace_id": uid, "query": query, "top_k": top_k,
            "use_reranking": rerank, "expand_parents": expand
        })

    def history(self, **filters):
        params = {k: v for k, v in filters.items() if v is not None}
        return self._request("GET", "/research/history", params=params)

    def record(self, uid):
        return self._request("GET", "/research/history/" + segment(uid))

    def response(self, uid):
        return self._request("GET", "/research/history/" + segment(uid) + "/response")

    def delete_record(self, uid):
        return self._request("DELETE", "/research/history/" + segment(uid))

    def stats(self):
        return self._request("GET", "/research/cache/stats")

    def cleanup(self):
        return self._request("POST", "/research/cache/cleanup")

    def clear(self, workspace=None):
        path = "/research/cache"
        if workspace:
            path += "/workspace/" + segment(workspace)
        return self._request("DELETE", path)

    def report(self, uid):
        return self._request("GET", "/reports/" + segment(uid))

    def download(self, uid: str, kind: str) -> bytes:
        if kind not in {"pdf", "markdown"}:
            raise APIError("Unsupported export format.")
        data = self._request("GET", f"/reports/{segment(uid)}/{kind}", binary=True,
                             timeout=PROCESS_TIMEOUT)
        if not data or (kind == "pdf" and not data.startswith(b"%PDF-")):
            raise APIError("The exported file was invalid.")
        return data
