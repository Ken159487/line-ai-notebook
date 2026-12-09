from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse

import httpx


class WebContentError(RuntimeError):
    pass


# r172: a link sent to Nota is fetched by the Pi itself when Firecrawl cannot
# (Threads, Google Drive, or Firecrawl down). It must reach only the public
# internet: a public page could redirect to the home network (the router,
# Home Assistant at 192.168.0.10), and a public name could point at it. The
# check used to look only at a literal address in the link itself.
MAX_REDIRECTS = 5
Resolve = Callable[[str], Awaitable[list[str]]]


class InsideNetworkError(httpx.ConnectError):
    """A host that is, or resolves to, an address that is not public."""


async def _resolve(host: str) -> list[str]:
    try:
        return [str(ipaddress.ip_address(host))]
    except ValueError:
        pass
    found = await asyncio.get_running_loop().getaddrinfo(
        host, None, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(item[4][0]) for item in found))


class PublicOnlyTransport(httpx.AsyncBaseTransport):
    """Every request -- every redirect too, which httpx sends through here
    -- has its host resolved, and each address must be public (not private,
    loopback, link-local, reserved...). The connection then goes to the
    address checked, so a name cannot point elsewhere between the check and
    the connection; TLS still verifies the certificate for the name
    (sni_hostname) and the Host header keeps it."""

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None,
                 resolve: Resolve | None = None) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()
        self._resolve = resolve or _resolve

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        try:
            addresses = await self._resolve(host)
        except OSError as error:
            raise httpx.ConnectError(f"找不到這個網址：{host}", request=request) from error
        if not addresses or not all(ipaddress.ip_address(a).is_global for a in addresses):
            raise InsideNetworkError("不支援內部網路網址", request=request)
        # A new request: the one httpx keeps (its redirects are worked out
        # from it) still names the host.
        pinned = httpx.Request(
            request.method,
            request.url.copy_with(host=addresses[0]),
            headers=request.headers,
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": host},
        )
        return await self._inner.handle_async_request(pinned)

    async def aclose(self) -> None:
        await self._inner.aclose()


@dataclass(slots=True)
class WebPageContent:
    url: str
    title: str
    description: str
    content: str


class _PageMetadataParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._inside_title = False
        self.title_parts: list[str] = []
        self.metadata: dict[str, str] = {}

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        lowered = tag.lower()
        if lowered == "title":
            self._inside_title = True
            return
        if lowered != "meta":
            return
        values = {
            key.lower(): value
            for key, value in attrs
            if value is not None
        }
        name = (values.get("property") or values.get("name") or "").lower()
        content = values.get("content", "").strip()
        if name and content and name not in self.metadata:
            self.metadata[name] = content

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._inside_title = False

    def handle_data(self, data: str) -> None:
        if self._inside_title and data.strip():
            self.title_parts.append(data.strip())


class FirecrawlService:
    DIRECT_ONLY_HOSTS = {
        "drive.google.com",
        "docs.google.com",
        "threads.com",
        "www.threads.com",
        "threads.net",
        "www.threads.net",
    }

    def __init__(
        self,
        api_key: str = "",
        api_url: str = "https://api.firecrawl.dev",
        client: httpx.AsyncClient | None = None,
        direct_client: httpx.AsyncClient | None = None,
    ):
        self.api_key = api_key.strip()
        self.api_url = api_url.rstrip("/")
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=15.0),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            follow_redirects=True,
        )
        # r172: the Pi's own fetch of a page, public addresses only. A client
        # given for tests serves both, as before.
        self._owns_direct = direct_client is None and client is None
        if self._owns_direct:
            direct_client = httpx.AsyncClient(
                transport=PublicOnlyTransport(),
                timeout=httpx.Timeout(30.0, connect=10.0),
                follow_redirects=True,
                max_redirects=MAX_REDIRECTS,
            )
        self.direct_client = direct_client or self.client
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()
        if self._owns_direct:
            await self.direct_client.aclose()

    async def scrape(self, url: str) -> WebPageContent:
        normalized_url = self._validate_public_url(url)
        hostname = (urlparse(normalized_url).hostname or "").lower()
        if hostname in self.DIRECT_ONLY_HOSTS:
            return await self._scrape_direct(normalized_url)
        try:
            return await self._scrape_firecrawl(normalized_url)
        except WebContentError as firecrawl_error:
            try:
                return await self._scrape_direct(normalized_url)
            except WebContentError as direct_error:
                raise firecrawl_error from direct_error

    async def _scrape_firecrawl(self, normalized_url: str) -> WebPageContent:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            response = await self.client.post(
                f"{self.api_url}/v2/scrape",
                headers=headers,
                json={
                    "url": normalized_url,
                    "formats": ["markdown"],
                    "onlyMainContent": True,
                    "blockAds": True,
                    "maxAge": 0,
                },
            )
        except httpx.HTTPError as error:
            raise WebContentError(f"無法連線至網頁擷取服務：{error}") from error
        if response.status_code >= 400:
            message = self._error_message(response)
            raise WebContentError(
                f"網頁擷取服務回傳 {response.status_code}：{message}"
            )
        try:
            payload = response.json()
        except ValueError as error:
            raise WebContentError("網頁擷取服務回傳了無效資料") from error
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise WebContentError("網頁擷取服務沒有回傳頁面內容")
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        title = self._first_text(metadata, "title", "ogTitle")
        description = self._first_text(metadata, "description", "ogDescription")
        content = data.get("markdown")
        if not isinstance(content, str):
            content = ""
        content = content.strip()
        if not content and not title and not description:
            raise WebContentError("這個網址沒有可辨識的公開內容")
        source_url = self._first_text(metadata, "sourceURL", "url") or normalized_url
        return WebPageContent(
            url=source_url,
            title=title,
            description=description,
            content=content[:80_000],
        )

    async def _scrape_direct(self, normalized_url: str) -> WebPageContent:
        hostname = (urlparse(normalized_url).hostname or "").lower()
        is_threads = hostname in {
            "threads.com",
            "www.threads.com",
            "threads.net",
            "www.threads.net",
        }
        user_agents = [
            (
                "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/127.0 Safari/537.36"
            )
        ]
        if is_threads:
            user_agents = [
                "facebookexternalhit/1.1",
                (
                    "Mozilla/5.0 (compatible; Googlebot/2.1; "
                    "+http://www.google.com/bot.html)"
                ),
                (
                    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) "
                    "AppleWebKit/605.1.15 Version/18.0 "
                    "Mobile/15E148 Safari/604.1"
                ),
            ]
        if is_threads and urlparse(normalized_url).path.startswith("/share/"):
            try:
                await self.direct_client.get(
                    normalized_url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (X11; Linux aarch64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/127.0 Safari/537.36"
                        ),
                        "Accept": "text/html,application/xhtml+xml",
                    },
                    follow_redirects=True,
                )
            except httpx.HTTPError:
                pass
        last_error: WebContentError | None = None
        for user_agent in user_agents:
            try:
                response = await self.direct_client.get(
                    normalized_url,
                    headers={
                        "User-Agent": user_agent,
                        "Accept": "text/html,application/xhtml+xml",
                        "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
                    },
                    follow_redirects=True,
                )
                return self._parse_direct_response(
                    response,
                    reject_threads_login=is_threads,
                )
            except InsideNetworkError as error:
                raise WebContentError("不支援內部網路網址") from error
            except httpx.HTTPError as error:
                last_error = WebContentError(f"無法直接讀取這個網址：{error}")
            except WebContentError as error:
                last_error = error
        if last_error is not None:
            raise last_error
        raise WebContentError("無法直接讀取這個網址")

    def _parse_direct_response(
        self,
        response: httpx.Response,
        *,
        reject_threads_login: bool,
    ) -> WebPageContent:
        if response.status_code >= 400:
            raise WebContentError(f"原網站回傳 {response.status_code}")
        content_type = response.headers.get("content-type", "").lower()
        if "html" not in content_type:
            raise WebContentError("原網站沒有提供可辨識的公開頁面")
        parser = _PageMetadataParser()
        try:
            parser.feed(response.text[:2_000_000])
        except Exception as error:
            raise WebContentError("原網站頁面格式無法辨識") from error
        title = self._clean_metadata(
            parser.metadata.get("og:title")
            or " ".join(parser.title_parts)
        )
        description = self._clean_metadata(
            parser.metadata.get("og:description")
            or parser.metadata.get("description")
        )
        if reject_threads_login and "error=invalid_post" in str(response.url):
            raise WebContentError("Threads 貼文不存在或已被移除")
        if reject_threads_login and (
            title in {"Threads", "Threads • 登入"}
            or "使用你的 Instagram 登入" in description
        ):
            raise WebContentError("Threads 只回傳登入頁")
        if not title and not description:
            raise WebContentError("這個網址沒有可辨識的公開標題或內容")
        content = "\n".join(
            value
            for value in (title, description)
            if value
        )
        return WebPageContent(
            url=str(response.url),
            title=title,
            description=description,
            content=content[:80_000],
        )

    @staticmethod
    def _validate_public_url(url: str) -> str:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise WebContentError("只支援公開的 http 或 https 網址")
        if parsed.username or parsed.password:
            raise WebContentError("不支援包含帳號密碼的網址")
        hostname = parsed.hostname.lower().rstrip(".")
        if hostname == "localhost" or hostname.endswith((".local", ".internal")):
            raise WebContentError("不支援內部網路網址")
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            pass
        else:
            if not address.is_global:
                raise WebContentError("不支援內部網路網址")
        return parsed.geturl()

    @staticmethod
    def _first_text(values: dict[str, Any], *keys: str) -> str:
        for key in keys:
            value = values.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _clean_metadata(value: str | None) -> str:
        if not value:
            return ""
        return " ".join(unescape(value).split())[:20_000]

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text[:300] or "未知錯誤"
        if isinstance(payload, dict):
            for key in ("error", "message"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()[:300]
        return str(payload)[:300]
