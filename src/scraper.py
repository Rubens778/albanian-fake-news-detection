import argparse
import logging
import os
import re
import sys
import time
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from urllib.parse import urlparse, urljoin, urlunparse

import pandas as pd
import requests
from bs4 import BeautifulSoup


#run configuration
@dataclass
class RunConfig:
    debug: bool = False

    @property
    def max_articles(self) -> int:
        return 25 if self.debug else 200

    @property
    def article_delay(self) -> tuple:
        return (0.1, 0.3) if self.debug else (0.4, 1.0)

    @property
    def page_delay(self) -> tuple:
        return (0.2, 0.5) if self.debug else (0.7, 1.5)

    @property
    def max_empty_pages(self) -> int:
        return 2 if self.debug else 3

    @property
    def max_pages(self) -> int:
        return 5 if self.debug else 25

    @property
    def log_level(self) -> int:
        return logging.DEBUG if self.debug else logging.INFO


#section 2 — source configuration
@dataclass
class SourceConfig:
    name:              str
    label:             int
    domain:            str
    page_patterns:     list = field(default_factory=list)
    link_selectors:    Optional[list] = None
    content_selectors: Optional[list] = None
    homepage_fallback: Optional[str] = None
    extra_headers:     Optional[dict] = None


RELIABLE_SOURCES = [
    SourceConfig("Panorama", 0, "https://www.panorama.com.al",
        page_patterns=[
            "https://www.panorama.com.al/category/aktualitet/page/{page}/",
            "https://www.panorama.com.al/category/politike/page/{page}/",
            "https://www.panorama.com.al/page/{page}/",
        ],
        homepage_fallback="https://www.panorama.com.al"),
    SourceConfig("Balkan Web", 0, "https://www.balkanweb.com",
        page_patterns=[
            "https://www.balkanweb.com/category/aktualitet/page/{page}/",
            "https://www.balkanweb.com/category/lajme/page/{page}/",
            "https://www.balkanweb.com/page/{page}/",
            "https://balkanweb.com/page/{page}/",
        ],
        homepage_fallback="https://www.balkanweb.com"),
    SourceConfig("Shekulli", 0, "https://shekulli.com.al",
        page_patterns=[
            "https://shekulli.com.al/category/aktualitet/page/{page}/",
            "https://shekulli.com.al/category/politike/page/{page}/",
            "https://shekulli.com.al/page/{page}/",
            "https://www.shekulli.com.al/page/{page}/",
        ],
        homepage_fallback="https://shekulli.com.al"),
    SourceConfig("ABC News Albania", 0, "https://abcnews.al",
        page_patterns=[
            "https://abcnews.al/category/lajme/page/{page}/",
            "https://abcnews.al/category/aktualitet/page/{page}/",
            "https://abcnews.al/page/{page}/",
            "https://www.abcnews.al/page/{page}/",
        ]),
    SourceConfig("Monitor", 0, "https://monitor.al",
        page_patterns=[
            "https://monitor.al/category/ekonomi/page/{page}/",
            "https://monitor.al/category/lajme/page/{page}/",
            "https://monitor.al/page/{page}/",
        ]),
    SourceConfig("Mapo", 0, "https://mapo.al",
        page_patterns=[
            "https://mapo.al/category/aktualitet/page/{page}/",
            "https://mapo.al/category/politike/page/{page}/",
            "https://mapo.al/page/{page}/",
            "https://www.mapo.al/page/{page}/",
        ]),
    SourceConfig("Top Channel", 0, "https://top-channel.tv",
        page_patterns=[
            "https://top-channel.tv/category/lajme/page/{page}/",
            "https://top-channel.tv/lajme/page/{page}/",
            "https://top-channel.tv/page/{page}/",
            "https://www.top-channel.tv/page/{page}/",
        ],
        link_selectors=[
            "h2.entry-title a", "h3.entry-title a", ".td-module-title a",
            ".entry-title a", ".item-details a", "article h2 a",
            "article h3 a", "h2 a", "h3 a",
        ],
        homepage_fallback="https://top-channel.tv"),
    SourceConfig("TV Klan", 0, "https://www.tvklan.al",
        page_patterns=[
            "https://www.tvklan.al/lajme/page/{page}/",
            "https://www.tvklan.al/category/lajme/page/{page}/",
            "https://www.tvklan.al/page/{page}/",
            "https://tvklan.al/page/{page}/",
        ],
        link_selectors=[
            ".td-module-title a", "h2.entry-title a", "h3.entry-title a",
            ".entry-title a", ".news-item a", "article h2 a",
            "article h3 a", "h2 a", "h3 a",
        ],
        homepage_fallback="https://www.tvklan.al"),
    SourceConfig("Exit News", 0, "https://exit.al",
        page_patterns=[
            "https://exit.al/news/page/{page}/",
            "https://exit.al/category/news/page/{page}/",
            "https://exit.al/page/{page}/",
        ]),
    SourceConfig("Reporter", 0, "https://reporter.al",
        page_patterns=[
            "https://reporter.al/category/aktualitet/page/{page}/",
            "https://reporter.al/page/{page}/",
            "https://www.reporter.al/page/{page}/",
        ]),
    SourceConfig("Shqiptarja", 0, "https://shqiptarja.com",
        page_patterns=[
            "https://shqiptarja.com/category/aktualitet/page/{page}/",
            "https://shqiptarja.com/page/{page}/",
            "https://www.shqiptarja.com/page/{page}/",
        ]),
    SourceConfig("Tirana Post", 0, "https://tiranapost.al",
        page_patterns=[
            "https://tiranapost.al/category/lajme/page/{page}/",
            "https://tiranapost.al/page/{page}/",
        ]),
    SourceConfig("Euronews Albania", 0, "https://www.euronews.al",
        page_patterns=[
            "https://www.euronews.al/lajme/page/{page}/",
            "https://www.euronews.al/category/lajme/page/{page}/",
            "https://www.euronews.al/page/{page}/",
            "https://euronews.al/page/{page}/",
        ],
        link_selectors=[
            ".td-module-title a", "h2.entry-title a", "h3.entry-title a",
            ".article__title a", ".o-block-listing__title a",
            "article h2 a", "article h3 a", ".card-title a", "h2 a", "h3 a",
        ],
        content_selectors=[".article__content", ".td-post-content", ".entry-content", "article"]),
    SourceConfig("Argumentum", 0, "https://www.argumentum.al",
        page_patterns=[
            "https://www.argumentum.al/category/aktualitet/page/{page}/",
            "https://www.argumentum.al/page/{page}/",
        ]),
    SourceConfig("Respublica", 0, "https://www.respublica.al",
        page_patterns=[
            "https://www.respublica.al/category/politike/page/{page}/",
            "https://www.respublica.al/page/{page}/",
        ]),
]

UNRELIABLE_SOURCES = [
    SourceConfig("Syri", 1, "https://www.syri.net",
        page_patterns=[
            "https://www.syri.net/category/politike/page/{page}/",
            "https://www.syri.net/category/lajme/page/{page}/",
            "https://www.syri.net/page/{page}/",
            "https://syri.net/page/{page}/",
        ],
        homepage_fallback="https://www.syri.net"),
    SourceConfig("Lapsi", 1, "https://lapsi.al",
        page_patterns=[
            "https://lapsi.al/category/lajme/page/{page}/",
            "https://lapsi.al/category/aktualitet/page/{page}/",
            "https://lapsi.al/page/{page}/",
            "https://www.lapsi.al/page/{page}/",
        ],
        homepage_fallback="https://lapsi.al"),
    SourceConfig("Albeu", 1, "https://www.albeu.com",
        page_patterns=[
            "https://www.albeu.com/shqiperi/page/{page}/",
            "https://www.albeu.com/category/shqiperi/page/{page}/",
            "https://www.albeu.com/page/{page}/",
            "https://albeu.com/page/{page}/",
        ]),
    SourceConfig("Fjala Jone", 1, "https://fjalajone.com",
        page_patterns=[
            "https://fjalajone.com/category/politike/page/{page}/",
            "https://fjalajone.com/category/lajme/page/{page}/",
            "https://fjalajone.com/page/{page}/",
            "https://www.fjalajone.com/page/{page}/",
        ],
        homepage_fallback="https://fjalajone.com"),
    SourceConfig("NOA", 1, "https://noa.al",
        page_patterns=[
            "https://noa.al/category/lajme/page/{page}/",
            "https://noa.al/page/{page}/",
            "https://www.noa.al/page/{page}/",
            "https://www.noa.al/category/lajme/page/{page}/",
        ],
        homepage_fallback="https://noa.al"),
    SourceConfig("Zemra", 1, "https://www.zemra.org",
        page_patterns=[
            "https://www.zemra.org/category/lajme/page/{page}/",
            "https://www.zemra.org/page/{page}/",
            "https://zemra.org/page/{page}/",
        ]),
    SourceConfig("Revista Shenja", 1, "https://www.revistashenja.com",
        page_patterns=[
            "https://www.revistashenja.com/category/aktualitet/page/{page}/",
            "https://www.revistashenja.com/page/{page}/",
            "https://revistashenja.com/page/{page}/",
        ],
        homepage_fallback="https://www.revistashenja.com"),
    SourceConfig("Politiko", 1, "https://www.politiko.al",
        page_patterns=[
            "https://www.politiko.al/category/politike/page/{page}/",
            "https://www.politiko.al/page/{page}/",
            "https://politiko.al/page/{page}/",
            "https://politiko.al/category/lajme/page/{page}/",
        ],
        homepage_fallback="https://www.politiko.al"),
    SourceConfig("Ora News", 1, "https://ora.news",
        page_patterns=[
            "https://ora.news/category/lajme/page/{page}/",
            "https://ora.news/page/{page}/",
            "https://www.ora.news/page/{page}/",
        ],
        homepage_fallback="https://ora.news"),
    SourceConfig("Shqip", 1, "https://shqip.com",
        page_patterns=[
            "https://shqip.com/category/lajme/page/{page}/",
            "https://shqip.com/page/{page}/",
            "https://www.shqip.com/page/{page}/",
        ]),
    SourceConfig("Shqiperia", 1, "https://www.shqiperia.com",
        page_patterns=[
            "https://www.shqiperia.com/category/lajme/page/{page}/",
            "https://www.shqiperia.com/page/{page}/",
            "https://shqiperia.com/page/{page}/",
        ]),
    SourceConfig("Shqiptaret", 1, "https://shqiptaret.com",
        page_patterns=[
            "https://shqiptaret.com/category/lajme/page/{page}/",
            "https://shqiptaret.com/page/{page}/",
            "https://www.shqiptaret.com/page/{page}/",
        ],
        homepage_fallback="https://shqiptaret.com"),
]

ALL_SOURCES = RELIABLE_SOURCES + UNRELIABLE_SOURCES

GENERIC_LINK_SELECTORS = [
    ".td-module-title a", "h2.entry-title a", "h3.entry-title a",
    "h1.entry-title a", ".post-title a", ".entry-title a",
    ".article-title a", ".jeg_post_title a",
    "article h2 a", "article h3 a", "h2 a[href]", "h3 a[href]",
]

GENERIC_CONTENT_SELECTORS = [
    ".td-post-content", ".entry-content", ".post-content",
    ".article-content", ".article-body", ".content-body",
    ".td-ss-main-content", ".jeg_content",
    ".single-post-content", "article .content", "article",
]

NON_ARTICLE_KEYWORDS = [
     "/tag/", "/author/", "/feed",
    "wp-login", "wp-admin", "wp-content", "wp-json", "cdn-cgi",
    "#", "javascript:", "mailto:",
    ".jpg", ".jpeg", ".png", ".gif", ".pdf", ".mp4",
    "/search", "/cart", "/shop", "/register",
]


#logging setup
def setup_logging(cfg: RunConfig) -> logging.Logger:
    fmt = "%(asctime)s [%(levelname)-8s] %(message)s"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("scraper.log", encoding="utf-8", mode="a"),
    ]
    logging.basicConfig(level=cfg.log_level, format=fmt, handlers=handlers, force=True)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("charset_normalizer").setLevel(logging.WARNING)
    return logging.getLogger("scraper")


#http session setup
def build_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept":          "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "sq,en-US;q=0.9,en;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection":      "keep-alive",
        "Cache-Control":   "max-age=0",
        "Referer":         "https://www.google.com/",
    })
    adapter = requests.adapters.HTTPAdapter(max_retries=2)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


#url helpers
def normalize_url(url: str) -> str:
    try:
        p = urlparse(url)
        return urlunparse((
            p.scheme.lower(), p.netloc.lower(),
            p.path.rstrip("/"), p.params, p.query, ""
        ))
    except Exception:
        return url


def domain_root(url: str) -> str:
    """Bare domain without www for comparison."""
    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""


def same_domain(url: str, source_domain: str) -> bool:
    return domain_root(url) == domain_root(source_domain)


def url_depth(url: str) -> int:
    try:
        return len([s for s in urlparse(url).path.strip("/").split("/") if s])
    except Exception:
        return 0


#section 6 — text preprocessing
# Pre-compiled patterns
_DATE_RE   = re.compile(r'/\d{4}/\d{1,2}/\d{1,2}/')
_SLUG_RE   = re.compile(r'/[a-z0-9\-]{10,}/?$', re.IGNORECASE)
_DIGITS_RE = re.compile(r'^\d+$')


def generate_domain_variants(url: str) -> list:
    """
    P-4: For any URL generate www and non-www variants.
    Ensures we never miss a source due to www inconsistency.
    """
    parsed = urlparse(url)
    host   = parsed.netloc.lower()
    variants = {url}

    if host.startswith("www."):
        non_www = host[4:]
        variants.add(url.replace(host, non_www, 1))
    else:
        variants.add(url.replace(host, "www." + host, 1))

    return list(variants)


def is_single_article_url(url: str) -> bool:
    """
    P-3: Detect if a URL looks like a single article page.
    Used to reject pagination patterns that redirect to one article.

    Positive signals:
      - date pattern present (/2024/03/21/) with a slug
      - 3+ path segments with a long final slug
    """
    try:
        path     = urlparse(url).path.strip("/")
        segments = [s for s in path.split("/") if s]

        if len(segments) < 2:
            return False

        last = segments[-1]

        # Date pattern + slug = single article
        if _DATE_RE.search(url) and len(last) > 8:
            return True

        # Deep path with long slug
        if len(segments) >= 3 and len(last) > 10 and not last.isdigit():
            return True

        return False
    except Exception:
        return False


def is_homepage_redirect(requested: str, final: str) -> bool:
   
    req_path   = urlparse(requested).path.rstrip("/")
    final_path = urlparse(final).path.rstrip("/")

    # Same path after stripping trailing slash → NOT a homepage redirect
    if req_path == final_path:
        return False

    # Final is root — only bad if request was paginated
    if final_path in ("", "/"):
        paginated_signals = ["/page/", "paged=", "/category/", "/tag/"]
        return any(sig in requested for sig in paginated_signals)

    # Final path dramatically shorter — only flag if request was paginated
    if req_path and len(final_path) < len(req_path) * 0.5:
        if any(sig in requested for sig in ["/page/", "paged=", "/p/"]):
            return True

    return False


def is_article_url(url: str, source: SourceConfig) -> bool:
   
    if not url or not url.startswith("http"):
        return False
    if not same_domain(url, source.domain):
        return False
    if any(kw in url for kw in NON_ARTICLE_KEYWORDS):
        return False

    path = urlparse(url).path.strip("/")
    segments = [s for s in path.split("/") if s]

    if not segments:
        return False

    last = segments[-1]

    # Reject only extremely short last segments
    if len(last) < 3:
        return False

    # If last segment is numeric, still allow it when URL is deep enough
    if _DIGITS_RE.match(last):
        return len(segments) >= 2

    # Positive signals
    if _DATE_RE.search(url):
        return True
    if _SLUG_RE.search(url):
        return True
    if len(segments) >= 2:
        return True

    return False

#link extractor
class LinkExtractor:
    """
    Three independent strategies:
      A) CSS selectors (per-site or generic)
      B) Heuristic scan of all <a> tags
      C) Date-pattern regex scan
    """

    def extract(
        self,
        soup:     BeautifulSoup,
        page_url: str,
        source:   SourceConfig,
        log:      logging.Logger,
    ) -> list:
        links    = set()
        selectors = source.link_selectors or GENERIC_LINK_SELECTORS

        # A: CSS selectors
        for selector in selectors:
            try:
                for a in soup.select(selector):
                    href = a.get("href", "").strip()
                    if href:
                        href = urljoin(page_url, href)
                        if is_article_url(href, source):
                            links.add(normalize_url(href))
            except Exception as e:
                log.warning(f"    [Extractor] Selector error {selector!r}: {e}")

        # B: heuristic scan
        for a in soup.find_all("a", href=True):
            try:
                href = urljoin(page_url, a["href"].strip())
                if is_article_url(href, source):
                    links.add(normalize_url(href))
            except Exception as e:
                log.debug(f"    [Extractor] Heuristic error: {e}")

        # C: date-pattern scan
        for a in soup.find_all("a", href=True):
            try:
                href = urljoin(page_url, a["href"].strip())
                if _DATE_RE.search(href) and same_domain(href, source.domain):
                    links.add(normalize_url(href))
            except Exception as e:
                log.debug(f"    [Extractor] Date-pattern error: {e}")

        result = [l for l in links if not any(kw in l for kw in NON_ARTICLE_KEYWORDS)]
        log.debug(f"    [Extractor] {page_url!r} → {len(result)} links")
        return result


#domain prober
class DomainProber:
    """
    P-1: Never stops early on single 404 — tests all pattern variants.
    P-2: Homepage redirect detection is www/trailing-slash safe.
    P-3: Rejects patterns that redirect to single article pages.
    P-4: Tests www AND non-www variant for every pattern.
    P-5: Fake source recovery via thorough variant + fallback testing.
    P-6: Homepage fallback uses same www-agnostic validation.
    """

    def __init__(
        self,
        session:   requests.Session,
        extractor: LinkExtractor,
        cfg:       RunConfig,
        log:       logging.Logger,
    ):
        self.session   = session
        self.extractor = extractor
        self.cfg       = cfg
        self.log       = log

    def fetch(self, url: str, extra_headers: Optional[dict] = None) -> Optional[requests.Response]:
        headers = extra_headers or {}
        try:
            resp = self.session.get(url, timeout=20, headers=headers, allow_redirects=True)
            if resp.url != url:
                self.log.debug(f"    REDIRECT  {url}\n               → {resp.url}")
            else:
                self.log.debug(f"    FETCH     {url}  [{resp.status_code}]")
            return resp
        except requests.exceptions.ConnectionError as e:
            self.log.warning(f"    CONNECTION ERROR: {url} → {e}")
        except requests.exceptions.Timeout:
            self.log.warning(f"    TIMEOUT: {url}")
        except Exception as e:
            self.log.warning(f"    FETCH ERROR: {url} → {type(e).__name__}: {e}")
        return None

    def _validate(
        self,
        resp:    requests.Response,
        req_url: str,
        source:  SourceConfig,
    ) -> tuple:
        """
        P-2: Uses corrected is_homepage_redirect (www-safe).
        P-3: Rejects patterns that land on single article pages.
        Returns (is_valid, links, rejection_reason).
        """
        if resp.status_code in (403, 404, 410, 429):
            return False, [], f"HTTP {resp.status_code}"

        if resp.status_code != 200:
            return False, [], f"HTTP {resp.status_code}"

        final_url = resp.url

        # P-2: www-safe homepage redirect check
        if is_homepage_redirect(req_url, final_url):
            return False, [], f"Homepage redirect: {req_url} → {final_url}"

        # Cross-domain check (www-agnostic)
        req_root   = domain_root(req_url)
        final_root = domain_root(final_url)
        if req_root and final_root and req_root != final_root:
            return False, [], f"Cross-domain redirect: {req_root} → {final_root}"

        # P-3: reject pagination → single article redirect
        if is_single_article_url(final_url) and "/page/" in req_url:
            return False, [], f"Redirected to single article: {final_url}"

        # Low content check (JS-rendered or empty)
        soup     = BeautifulSoup(resp.text, "html.parser")
        text_len = len(soup.get_text(strip=True))
        if text_len < 120:
            return False, [], f"Low content ({text_len} chars)"


        # Extract links — accept >= 1
        links = self.extractor.extract(soup, final_url, source, self.log)
        if len(links) < 1:
            return False, [], "No valid article links found"

        return True, links, ""

    def find_working_pattern(self, source: SourceConfig) -> Optional[str]:
        """
        P-1: Never stops early on single 404 — tests all patterns.
        P-4: Each pattern tested with www AND non-www variants.
        P-5: Fake source recovery via exhaustive variant testing.
        P-6: Homepage fallback is www-agnostic.
        """
        self.log.info(f"  [{source.name}] Probing {len(source.page_patterns)} patterns ...")

        for pattern in source.page_patterns:
            base_url = pattern.format(page=1)
            # P-4: generate www + non-www variants for every pattern
            variants = generate_domain_variants(base_url)

            for url in variants:
                resp = self.fetch(url, source.extra_headers)

                if resp is None:
                    self.log.debug(f"    SKIP (no response): {url}")
                    continue

                valid, links, reason = self._validate(resp, url, source)

                # P-1/P-5: log every attempt in full detail
                self.log.debug(
                    f"    PATTERN {'OK' if valid else 'FAIL'}: {url}\n"
                    f"      final_url = {resp.url}\n"
                    f"      links     = {len(links)}\n"
                    f"      reason    = {reason or 'passed'}"
                )

                if valid:
                    # Reconstruct pattern using the working variant's domain
                    working_domain = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
                    orig_domain    = f"{urlparse(base_url).scheme}://{urlparse(base_url).netloc}"
                    working_pattern = pattern.replace(orig_domain, working_domain)
                    self.log.info(
                        f"  [{source.name}] ✅ {working_pattern}  "
                        f"({len(links)} links)  "
                        f"[variant: {urlparse(url).netloc}]"
                    )
                    return working_pattern

                # P-1 FIX: 404 on one variant does NOT stop testing other patterns
                # Just log and continue, never break early
                if resp.status_code in (403, 404):
                    self.log.debug(
                        f"    [{source.name}] Variant {resp.status_code}: {url} — trying next"
                    )
                    continue

        # All patterns exhausted . try homepage fallback (www-agnostic)
        if source.homepage_fallback:
            self.log.info(f"  [{source.name}] Trying homepage fallback ...")
            fallback_variants = generate_domain_variants(source.homepage_fallback)

            for fb_url in fallback_variants:
                resp = self.fetch(fb_url, source.extra_headers)
                if resp is None:
                    continue

                valid, links, reason = self._validate(resp, fb_url, source)
                self.log.debug(
                    f"    FALLBACK {'OK' if valid else 'FAIL'}: {fb_url}\n"
                    f"      final_url = {resp.url}\n"
                    f"      links     = {len(links)}\n"
                    f"      reason    = {reason or 'passed'}"
                )

                if valid:
                    self.log.info(
                        f"  [{source.name}] ✅ Homepage fallback "
                        f"({len(links)} links) "
                        f"[variant: {urlparse(fb_url).netloc}]"
                    )
                    return source.homepage_fallback.rstrip("/") + "/{page}__homepage__"

        self.log.warning(f"  [{source.name}] ❌ No working pattern found.")
        return None

#article fetcher
class ArticleFetcher:
    """Fetches article pages. All errors logged — nothing swallowed."""

    def __init__(self, session: requests.Session, log: logging.Logger):
        self.session = session
        self.log     = log

    def fetch(self, url: str, source: SourceConfig) -> tuple:
        if not url or not url.startswith("http"):
            return "", ""
        try:
            resp = self.session.get(url, timeout=20, allow_redirects=True)
            if resp.status_code != 200:
                self.log.debug(f"    [Article] HTTP {resp.status_code}: {url}")
                return "", ""

            soup  = BeautifulSoup(resp.text, "html.parser")
            title = self._title(soup)
            self._strip_noise(soup)
            body  = self._body(soup, source)

            if len(body.split()) < 50:
                self.log.debug(f"    [Article] Too short ({len(body.split())} words): {url}")
                return "", ""

            return title, body

        except requests.exceptions.Timeout:
            self.log.warning(f"    [Article] Timeout: {url}")
        except requests.exceptions.ConnectionError as e:
            self.log.warning(f"    [Article] ConnectionError: {url} → {e}")
        except Exception as e:
            self.log.warning(f"    [Article] {type(e).__name__}: {url} → {e}")
        return "", ""

    def _title(self, soup: BeautifulSoup) -> str:
        h1 = soup.find("h1")
        if h1: return h1.get_text(strip=True)
        og = soup.find("meta", property="og:title")
        if og and og.get("content"): return og["content"].strip()
        t = soup.find("title")
        if t: return t.get_text(strip=True).split("|")[0].strip()
        return ""

    def _strip_noise(self, soup: BeautifulSoup) -> None:
        for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                         "figure", "figcaption", "form", "iframe", "noscript", "button"]):
            tag.decompose()
        for el in soup.select(
            ".sharedaddy,.jp-relatedposts,.comments-area,.sidebar,.widget,"
            ".advertisement,.ad-container,[id*='ad-'],.related-posts,.tags,.author-box"
        ):
            el.decompose()

    def _body(self, soup: BeautifulSoup, source: SourceConfig) -> str:
        selectors = source.content_selectors or GENERIC_CONTENT_SELECTORS
        for selector in selectors:
            try:
                el = soup.select_one(selector)
                if el:
                    text = " ".join(
                        p.get_text(strip=True) for p in el.find_all("p")
                        if len(p.get_text(strip=True)) > 25
                    )
                    if len(text) > 150:
                        return text
            except Exception as e:
                self.log.debug(f"    [Article] Content selector error {selector!r}: {e}")
        return " ".join(
            p.get_text(strip=True) for p in soup.find_all("p")
            if len(p.get_text(strip=True)) > 30
        )


#source collector
class SourceCollector:

    def __init__(
        self,
        prober:    DomainProber,
        extractor: LinkExtractor,
        fetcher:   ArticleFetcher,
        cfg:       RunConfig,
        log:       logging.Logger,
    ):
        self.prober    = prober
        self.extractor = extractor
        self.fetcher   = fetcher
        self.cfg       = cfg
        self.log       = log

    def collect(self, source: SourceConfig) -> list:
        pattern = self.prober.find_working_pattern(source)
        if not pattern:
            return []

        homepage_only = pattern.endswith("__homepage__")
        if homepage_only:
            pattern = source.homepage_fallback

        collected_urls: set = set()
        records:        list = []
        consecutive_empty = 0
        page_range = range(1, 2) if homepage_only else range(1, self.cfg.max_pages + 1)

        for page_num in page_range:
            if len(records) >= self.cfg.max_articles:
                break

            page_url = pattern if homepage_only else pattern.format(page=page_num)
            resp     = self.prober.fetch(page_url, source.extra_headers)

            if resp is None:
                consecutive_empty += 1
                if consecutive_empty >= self.cfg.max_empty_pages:
                    self.log.info(f"  [{source.name}] Stopping — {self.cfg.max_empty_pages} consecutive failures.")
                    break
                continue

            if resp.status_code in (403, 404, 410):
                self.log.info(f"  [{source.name}] Page {page_num}: HTTP {resp.status_code} — stopping.")
                break

            if resp.status_code != 200:
                consecutive_empty += 1
                self.log.warning(f"  [{source.name}] Page {page_num}: HTTP {resp.status_code}")
                if consecutive_empty >= self.cfg.max_empty_pages:
                    break
                continue

            soup  = BeautifulSoup(resp.text, "html.parser")
            links = self.extractor.extract(soup, resp.url, source, self.log)
            new   = [l for l in links if l not in collected_urls]

            if not new:
                consecutive_empty += 1
                self.log.debug(
                    f"  [{source.name}] Page {page_num}: 0 new links "
                    f"(streak {consecutive_empty}/{self.cfg.max_empty_pages})"
                )
                if consecutive_empty >= self.cfg.max_empty_pages:
                    self.log.info(f"  [{source.name}] {self.cfg.max_empty_pages} empty pages — stopping.")
                    break
                time.sleep(random.uniform(*self.cfg.page_delay))
                continue

            consecutive_empty = 0
            self.log.info(f"  [{source.name}] Page {page_num}: {len(new)} new links")

            for url in new:
                if len(records) >= self.cfg.max_articles:
                    break
                collected_urls.add(url)
                title, body = self.fetcher.fetch(url, source)
                if not body:
                    continue
                records.append({
                    "title":      title,
                    "body":       body,
                    "label":      source.label,
                    "source":     source.name,
                    "url":        url,
                    "scraped_at": datetime.now().isoformat(),
                })
                time.sleep(random.uniform(*self.cfg.article_delay))

            self.log.info(f"  [{source.name}] {len(records)} articles so far")
            time.sleep(random.uniform(*self.cfg.page_delay))

        return records

#dataset collector
class DatasetCollector:
    OUTPUT_PATH = "data/raw/articles.csv"

    def __init__(self, cfg: RunConfig, log: logging.Logger):
        self.cfg = cfg
        self.log = log
        session   = build_session()
        extractor = LinkExtractor()
        prober    = DomainProber(session, extractor, cfg, log)
        fetcher   = ArticleFetcher(session, log)
        self.src_collector = SourceCollector(prober, extractor, fetcher, cfg, log)

    def run(self, sources: list) -> pd.DataFrame:
        all_records, stats = [], {}
        mode = "DEBUG" if self.cfg.debug else "FULL"
        self.log.info(
            f"\n{'#'*60}\n"
            f"  Albanian Scraper v5.1 — {mode} MODE\n"
            f"  Sources: {len(sources)}  |  Max/source: {self.cfg.max_articles}\n"
            f"{'#'*60}"
        )

        for source in sources:
            self.log.info(
                f"\n{'='*60}\n"
                f"  SOURCE: {source.name}  "
                f"[{'REAL' if source.label==0 else 'FAKE'}]\n"
                f"{'='*60}"
            )
            records = self.src_collector.collect(source)
            stats[source.name] = {"count": len(records), "label": source.label}
            all_records.extend(records)
            self.log.info(f"  [{source.name}] ✔  {len(records)} articles.")

        df = pd.DataFrame(all_records)
        self._summary(stats, df)
        return df

    def save(self, df: pd.DataFrame) -> pd.DataFrame:
        os.makedirs(os.path.dirname(self.OUTPUT_PATH) or ".", exist_ok=True)
        if os.path.exists(self.OUTPUT_PATH):
            try:
                existing = pd.read_csv(self.OUTPUT_PATH, encoding="utf-8")
                before   = len(existing)
                df = (
                    pd.concat([existing, df])
                    .drop_duplicates(subset=["url"])
                    .reset_index(drop=True)
                )
                self.log.info(f"Merged {before} existing + new → {len(df)} unique total")
            except Exception as e:
                self.log.warning(f"Merge failed: {e}")
        df.to_csv(self.OUTPUT_PATH, index=False, encoding="utf-8")
        self.log.info(f"Saved → {self.OUTPUT_PATH}")
        return df

    def _summary(self, stats: dict, df: pd.DataFrame):
        self.log.info("\n" + "="*60 + "\nFINAL SUMMARY\n" + "="*60)
        r = f = 0
        for name, info in stats.items():
            tag = "REAL" if info["label"] == 0 else "FAKE"
            self.log.info(f"  [{tag}] {name:<25} {info['count']:>5}")
            if info["label"] == 0: r += info["count"]
            else: f += info["count"]
        self.log.info(f"  TOTAL: {len(df)}  REAL: {r}  FAKE: {f}")
        self.log.info("="*60)


#entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Albanian News Scraper v5.1")
    parser.add_argument("--debug", action="store_true",
        help="DEBUG mode: fast, verbose, 25 articles/source")
    parser.add_argument("--sources", nargs="+", metavar="NAME",
        help="Scrape specific sources only (e.g. --sources Panorama Syri)")
    args = parser.parse_args()

    cfg    = RunConfig(debug=args.debug)
    logger = setup_logging(cfg)

    sources = ALL_SOURCES
    if args.sources:
        name_set = set(args.sources)
        sources  = [s for s in ALL_SOURCES if s.name in name_set]
        if not sources:
            logger.error(f"No sources matched: {args.sources}")
            sys.exit(1)
        logger.info(f"Filtered to: {[s.name for s in sources]}")

    pipeline = DatasetCollector(cfg, logger)
    df       = pipeline.run(sources)

    if not df.empty:
        df = pipeline.save(df)
        print(f"\n✅ Final dataset : {df.shape}")
        print(f"   REAL (0)     : {(df['label']==0).sum()}")
        print(f"   FAKE (1)     : {(df['label']==1).sum()}")
    else:
        logger.error("Nothing collected. Check scraper.log for details.")
        sys.exit(1)
