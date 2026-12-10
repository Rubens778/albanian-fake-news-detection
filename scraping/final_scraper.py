# ╔═════════════════════════════════════════════════════════════════════╗
# ║  ALBANIAN FAKE NEWS — PHASE 1: ENHANCED SCRAPER                     ║
# ║  v2.0 — Dialect-aware, 58 sources, Albania + Kosovo                 ║
# ║                                                                     ║
# ║  TARGET : 10 000–15 000 raw articles                                ║
# ║  OUTPUT : /kaggle/working/data/raw/articles_raw_v2.csv              ║
# ║                                                                     ║
# ║  DIALECT HANDLING                                                   ║
# ║    Tosk  — standard Albanian (Albania-based sources)                ║
# ║    Gheg  — Kosovo/North-Macedonia variant                           ║
# ║    Both dialects are valid Albanian and are ACCEPTED.               ║
# ║    Each article is tagged with its detected dialect for             ║
# ║    downstream analysis. No article is rejected on dialect alone.    ║
# ║                                                                     ║
# ║  CHANGES FROM v1                                                    ║
# ║    + 14 new sources (58 total, up from 44)                          ║
# ║    + Per-source cap raised 300 → 600                                ║
# ║    + Full historical sitemap crawl (no page limit)                  ║
# ║    + Dialect detector (Tosk / Gheg / mixed / unknown)               ║
# ║    + Separate dialect-aware Albanian language validator             ║
# ║    + Quality gate: min 80 words (up from 40)                        ║
# ║    + Credibility scoring removed (moved to Phase 3)                 ║
# ║    + Cleaner output schema (no circular computed columns)           ║
# ║    + Audit log tracks every drop reason                             ║
# ╚═════════════════════════════════════════════════════════════════════╝


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 2 — Imports, paths, configuration                  ║
# ╚══════════════════════════════════════════════════════════╝
import os, re, json, time, random, logging, hashlib, warnings, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from urllib.parse import urlparse, urljoin
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import cloudscraper
from bs4 import BeautifulSoup
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────
# Override with SCRAPER_DATA_DIR env var for Kaggle or custom mount points.
BASE       = Path(os.environ.get("SCRAPER_DATA_DIR", Path(__file__).parent / "data"))
RAW_DIR    = BASE / "raw"
CKPT_DIR   = BASE / "checkpoints"
LOG_DIR    = BASE / "logs"
AUDIT_DIR  = BASE / "audit"

for d in [RAW_DIR, CKPT_DIR, LOG_DIR, AUDIT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

MASTER_CSV  = RAW_DIR / "articles_raw_v2.csv"
SEEN_FILE   = CKPT_DIR / "seen_urls_v2.json"
HASH_FILE   = CKPT_DIR / "seen_hashes_v2.json"
STATS_FILE  = CKPT_DIR / "label_counts_v2.json"
AUDIT_FILE  = AUDIT_DIR / "drop_log_v2.csv"

# ── Scraper config ──────────────────────────────────────────────────────
PER_SOURCE_CAP_DEFAULT    = 500
PER_SOURCE_CAP_RELIABLE   = 500    # equal caps — balance controlled by BalanceController
PER_SOURCE_CAP_UNRELIABLE = 500
MAX_PAGES                 = 80     # up from 40
MAX_EMPTY_STREAK          = 5
ARTICLE_DELAY             = (0.6, 1.2)
PAGE_DELAY                = (1.2, 2.5)
TIMEOUT                   = 20
RETRIES                   = 3
SAVE_EVERY                = 30
PARALLEL_WORKERS          = 3
MIN_WORD_COUNT            = 80     # up from 40
WP_API_PER_PAGE           = 100
MAX_SITEMAP_LINKS         = 5000   # cap sitemap collection — sites like Top Channel have 600K+

# ── Logging ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)s │ %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_DIR / "scraper_v2.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("alb_v2")
import urllib3; urllib3.disable_warnings()

# ── Audit log ────────────────────────────────────────────────────────────
_audit_rows: List[dict] = []
_audit_lock = threading.Lock()

def audit_drop(url: str, source: str, reason: str):
    with _audit_lock:
        _audit_rows.append({"url": url, "source": source, "reason": reason,
                             "ts": datetime.now(timezone.utc).isoformat()[:19]})

def flush_audit():
    with _audit_lock:
        if not _audit_rows:
            return
        rows = list(_audit_rows)
        _audit_rows.clear()
    pd.DataFrame(rows).to_csv(AUDIT_FILE, index=False, mode="a",
                               header=not AUDIT_FILE.exists())

log.info("✅ Config ready  min_words=%d  per_source_cap=%d",
         MIN_WORD_COUNT, PER_SOURCE_CAP_DEFAULT)


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 3 — Source definitions (58 sources)               ║
# ║                                                          ║
# ║  label=0  RELIABLE    — established, licensed, fact-   ║
# ║                         checked, editorially sound      ║
# ║  label=1  UNRELIABLE  — documented for misinformation  ║
# ║                         anonymous ownership, clickbait   ║
# ║                                                          ║
# ║  country  albania / kosovo                               ║
# ║  dialect  tosk / gheg  (primary expected dialect)       ║
# ╚══════════════════════════════════════════════════════════╝

SOURCES = [

    # ══ ALBANIA — RELIABLE ══════════════════════════════════════════════

    dict(name="Panorama", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2/T3",
         rationale="KKRT-licensed; RSF Albania 2022 reference outlet",
         domain="https://www.panorama.com.al",
         categories=["aktualitet","politike","ekonomi","shoqeri","kronika"],
         base_paginator="https://www.panorama.com.al/category/{cat}/page/{p}/",
         fallback_paginator="https://www.panorama.com.al/page/{p}/",
         rss_urls=["https://www.panorama.com.al/feed/",
                   "https://www.panorama.com.al/category/aktualitet/feed/"],
         sitemap="https://www.panorama.com.al/sitemap.xml"),

    dict(name="BalkanWeb", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2/T3",
         rationale="Est. 1999; AFP/Reuters source; Top Media editorial board",
         domain="https://www.balkanweb.com",
         categories=["aktualitet","politike","ekonomi","kronika","bota"],
         base_paginator="https://www.balkanweb.com/category/{cat}/page/{p}/",
         fallback_paginator="https://www.balkanweb.com/page/{p}/",
         rss_urls=["https://www.balkanweb.com/feed/",
                   "https://www.balkanweb.com/category/aktualitet/feed/"]),

    dict(name="Shekulli", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2/T3",
         rationale="Print legacy daily est.1997; Albanian Media Council member",
         domain="https://shekulli.com.al",
         categories=["aktualitet","politike","ekonomi","bota","kronika"],
         base_paginator="https://shekulli.com.al/category/{cat}/page/{p}/",
         fallback_paginator="https://shekulli.com.al/page/{p}/",
         rss_urls=["https://shekulli.com.al/feed/"]),

    dict(name="Top Channel", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2",
         rationale="Largest private TV broadcaster; KKRT since 2001; AFP wire partner",
         domain="https://top-channel.tv",
         categories=["lajme","politike","ekonomi","bota","shqiperi"],
         base_paginator="https://top-channel.tv/category/{cat}/page/{p}/",
         fallback_paginator="https://top-channel.tv/lajme/page/{p}/",
         link_selectors=["h2.entry-title a","h3.entry-title a",
                         ".td-module-title a","article h2 a"],
         rss_urls=["https://top-channel.tv/feed/"]),

    dict(name="TV Klan", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2",
         rationale="Second-largest KKRT-licensed broadcaster",
         domain="https://www.tvklan.al",
         categories=["lajme","politike","ekonomi","bota","shqiperi"],
         base_paginator="https://www.tvklan.al/category/{cat}/page/{p}/",
         fallback_paginator="https://www.tvklan.al/lajme/page/{p}/",
         rss_urls=["https://www.tvklan.al/feed/"]),

    dict(name="Euronews Albania", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2/T3",
         rationale="Licensed Euronews affiliate; Faktoje editorial partner",
         domain="https://www.euronews.al",
         categories=["lajme","shqiperi","bota","ekonomi","politike"],
         base_paginator="https://www.euronews.al/category/{cat}/page/{p}/",
         fallback_paginator="https://www.euronews.al/lajme/page/{p}/",
         rss_urls=["https://www.euronews.al/feed/"]),

    dict(name="Exit News", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="EUvsDisinfo partner; RSF cited; fact-checks Albanian government",
         domain="https://exit.al",
         categories=["news","analysis","politics","economy"],
         base_paginator="https://exit.al/category/{cat}/page/{p}/",
         fallback_paginator="https://exit.al/news/page/{p}/",
         rss_urls=["https://exit.al/feed/"]),

    dict(name="Reporter", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="OCCRP partner; BIRN affiliated; EU-funded investigative journalism",
         domain="https://reporter.al",
         categories=["aktualitet","politike","ekonomi","investigim"],
         base_paginator="https://reporter.al/category/{cat}/page/{p}/",
         fallback_paginator="https://reporter.al/page/{p}/",
         rss_urls=["https://reporter.al/feed/"]),

    dict(name="Monitor", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="Business weekly est.2000; IMF/World Bank Albania citations",
         domain="https://monitor.al",
         categories=["ekonomi","lajme","analiza","intervista"],
         base_paginator="https://monitor.al/category/{cat}/page/{p}/",
         fallback_paginator="https://monitor.al/page/{p}/",
         rss_urls=["https://monitor.al/feed/"]),

    dict(name="Shqiptarja", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2/T3",
         rationale="KKRT-licensed; Media Ownership Monitor Albania; 700K+ Facebook",
         domain="https://shqiptarja.com",
         categories=["aktualitet","politike","ekonomi","bota","kronika"],
         base_paginator="https://shqiptarja.com/category/{cat}/page/{p}/",
         fallback_paginator="https://shqiptarja.com/page/{p}/",
         rss_urls=["https://shqiptarja.com/feed/"]),

    dict(name="Mapo", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="Founded by Panorama journalists; independent editorial board",
         domain="https://mapo.al",
         categories=["aktualitet","politike","ekonomi","shoqeri"],
         base_paginator="https://mapo.al/category/{cat}/page/{p}/",
         fallback_paginator="https://mapo.al/page/{p}/",
         rss_urls=["https://mapo.al/feed/"]),

    dict(name="Argumentum", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="Fact-checking and analysis; Faktoje partnership references",
         domain="https://www.argumentum.al",
         categories=["aktualitet","politike","ekonomi","analiza"],
         base_paginator="https://www.argumentum.al/category/{cat}/page/{p}/",
         fallback_paginator="https://www.argumentum.al/page/{p}/",
         rss_urls=["https://www.argumentum.al/feed/"]),

    dict(name="Tirana Post", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="Independent digital outlet; European press freedom reports",
         domain="https://tiranapost.al",
         categories=["aktualitet","politike","ekonomi","bota"],
         base_paginator="https://tiranapost.al/category/{cat}/page/{p}/",
         fallback_paginator="https://tiranapost.al/page/{p}/",
         rss_urls=["https://tiranapost.al/feed/"]),

    dict(name="ABC News Albania", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2",
         rationale="KKRT-licensed TV broadcaster; 14-year history",
         domain="https://abcnews.al",
         categories=["lajme","aktualitet","politike","ekonomi","bota"],
         base_paginator="https://abcnews.al/category/{cat}/page/{p}/",
         fallback_paginator="https://abcnews.al/page/{p}/",
         rss_urls=["https://abcnews.al/feed/"]),

    dict(name="RTV Ora", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2",
         rationale="KKRT-licensed broadcaster; 14 years operation",
         domain="https://rtvora.com",
         categories=["lajme","aktualitet","politike","ekonomi"],
         base_paginator="https://rtvora.com/category/{cat}/page/{p}/",
         fallback_paginator="https://rtvora.com/page/{p}/",
         rss_urls=["https://rtvora.com/feed/"]),

    dict(name="Respublica", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="Political analysis; editorial board named; European think-tank contributor",
         domain="https://www.respublica.al",
         categories=["aktualitet","politike","ekonomi","analiza","opinion"],
         base_paginator="https://www.respublica.al/category/{cat}/page/{p}/",
         fallback_paginator="https://www.respublica.al/page/{p}/",
         rss_urls=["https://www.respublica.al/feed/"]),

    # ── NEW: Albania reliable additions ─────────────────────────────────

    dict(name="ATSH", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2",
         rationale="Albania's official national news agency; government-independent editorial mandate",
         domain="https://atsh.gov.al",
         is_wordpress=False,
         categories=["lajme","ekonomi","politike","bota"],
         base_paginator="https://atsh.gov.al/category/{cat}/page/{p}/",
         fallback_paginator="https://atsh.gov.al/page/{p}/",
         rss_urls=["https://atsh.gov.al/feed/"]),

    dict(name="Zeri i Amerikes", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="VOA Albanian service; international editorial standards; RSF cited",
         domain="https://www.zeriamerikes.com",
         is_wordpress=False,
         categories=["lajme","shqiperi","bota","ekonomi"],
         base_paginator="https://www.zeriamerikes.com/z/4514/page/{p}/",
         fallback_paginator="https://www.zeriamerikes.com/z/4514/page/{p}/",
         link_selectors=[".media-block__title a","h3.title a","h2.title a"],
         rss_urls=["https://www.zeriamerikes.com/api/zouqijmze/feed.rss"]),

    dict(name="A2 CNN Albania", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T2",
         rationale="CNN-affiliated KKRT-licensed broadcaster; editorial board named",
         domain="https://a2cnn.com",
         categories=["lajme","politike","ekonomi","bota","shqiperi"],
         base_paginator="https://a2cnn.com/category/{cat}/page/{p}/",
         fallback_paginator="https://a2cnn.com/page/{p}/",
         rss_urls=["https://a2cnn.com/feed/"]),

    dict(name="BIRN Albania", label=0, label_name="RELIABLE", country="albania",
         dialect="tosk", evidence="T3",
         rationale="OCCRP partner; used as reliable baseline in Canhasi et al.",
         domain="https://birn.eu.com",
         categories=["albania","balkans"],
         base_paginator="https://birn.eu.com/category/{cat}/page/{p}/",
         fallback_paginator="https://birn.eu.com/news/page/{p}/",
         rss_urls=["https://birn.eu.com/feed/"]),

    # ══ ALBANIA — UNRELIABLE ════════════════════════════════════════════

    dict(name="Syri", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4/T5",
         rationale="Multiple Faktoje.al verdicts 2020-2023; SEENPM Albania 2021",
         domain="https://www.syri.net",
         categories=["politike","lajme","aktualitet","bota","kronika"],
         base_paginator="https://www.syri.net/category/{cat}/page/{p}/",
         fallback_paginator="https://www.syri.net/page/{p}/",
         rss_urls=["https://www.syri.net/feed/"]),

    dict(name="Lapsi", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4/T5",
         rationale="SEENPM Albania 2021: repeated unverified political claims",
         domain="https://lapsi.al",
         categories=["lajme","aktualitet","politike","ekonomi","bota"],
         base_paginator="https://lapsi.al/category/{cat}/page/{p}/",
         fallback_paginator="https://lapsi.al/page/{p}/",
         rss_urls=["https://lapsi.al/feed/"]),

    dict(name="Albeu", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4",
         rationale="Multiple EUvsDisinfo entries; BIRN Albania 2023 disinformation study",
         domain="https://www.albeu.com",
         categories=["shqiperi","bota","showbiz","politike","kronika"],
         base_paginator="https://www.albeu.com/category/{cat}/page/{p}/",
         fallback_paginator="https://www.albeu.com/shqiperi/page/{p}/",
         rss_urls=["https://www.albeu.com/feed/"]),

    dict(name="Gazeta Impakt", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4",
         rationale="Faktoje.al verdicts; politically-affiliated ownership per MOM",
         domain="https://www.gazetaimpakt.com",
         categories=["lajme","aktualitet","politike","kronika"],
         base_paginator="https://www.gazetaimpakt.com/category/{cat}/page/{p}/",
         fallback_paginator="https://www.gazetaimpakt.com/page/{p}/",
         rss_urls=["https://www.gazetaimpakt.com/feed/"]),

    dict(name="Fax News", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T5",
         rationale="SEENPM Albania: amplification of unverified claims; no KKRT",
         domain="https://www.faxnews.al",
         categories=["lajme","aktualitet","politike","ekonomi"],
         base_paginator="https://www.faxnews.al/category/{cat}/page/{p}/",
         fallback_paginator="https://www.faxnews.al/page/{p}/",
         rss_urls=["https://www.faxnews.al/feed/"]),

    dict(name="JOQ Albania", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4/T5",
         rationale="ResPublica 2022: vaccine disinfo; 2M Facebook; no editorial vetting",
         domain="https://joqalbania.com",
         categories=["lajme","aktualitet","politike","showbiz","kronika"],
         base_paginator="https://joqalbania.com/category/{cat}/page/{p}/",
         fallback_paginator="https://joqalbania.com/page/{p}/",
         rss_urls=["https://joqalbania.com/feed/"]),

    dict(name="Dosja", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4",
         rationale="Anonymous ownership; multiple Faktoje.al article-level checks",
         domain="https://dosja.al",
         categories=["lajme","aktualitet","politike","ekonomi","kronika"],
         base_paginator="https://dosja.al/category/{cat}/page/{p}/",
         fallback_paginator="https://dosja.al/page/{p}/",
         rss_urls=["https://dosja.al/feed/"]),

    dict(name="Kryeartikull", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T5",
         rationale="Clickbait-only; no editorial board; no KKRT licence",
         domain="https://kryeartikull.com",
         categories=["lajme","aktualitet","politike","kronika"],
         base_paginator="https://kryeartikull.com/category/{cat}/page/{p}/",
         fallback_paginator="https://kryeartikull.com/page/{p}/",
         rss_urls=["https://kryeartikull.com/feed/"]),

    dict(name="Telegraf Albania", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T5",
         rationale="Online tabloid; BIRN Albania 2023 disinformation amplifier",
         domain="https://telegraf.al",
         categories=["lajme","aktualitet","politike","showbiz","kronika"],
         base_paginator="https://telegraf.al/category/{cat}/page/{p}/",
         fallback_paginator="https://telegraf.al/page/{p}/",
         rss_urls=["https://telegraf.al/feed/"]),

    dict(name="Fjala Jone", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4/T5",
         rationale="OBC Transeuropa 2021: partisan ownership; Faktoje.al checks",
         domain="https://fjalajone.com",
         categories=["lajme","aktualitet","politike","kronika"],
         base_paginator="https://fjalajone.com/category/{cat}/page/{p}/",
         fallback_paginator="https://fjalajone.com/page/{p}/",
         rss_urls=["https://fjalajone.com/feed/"]),

    dict(name="Gazeta Tema", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4/T5",
         rationale="OBC Transeuropa 2021: partisan ownership; Faktoje.al verdicts",
         domain="https://gazetatema.net",
         categories=["aktualitet","politike","ekonomi","kronika","bota"],
         base_paginator="https://gazetatema.net/category/{cat}/page/{p}/",
         fallback_paginator="https://gazetatema.net/page/{p}/",
         rss_urls=["https://gazetatema.net/feed/"]),

    dict(name="Java News", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4",
         rationale="Multiple Faktoje.al checks against specific articles",
         domain="https://javanews.al",
         categories=["lajme","aktualitet","politike","kronika"],
         base_paginator="https://javanews.al/category/{cat}/page/{p}/",
         fallback_paginator="https://javanews.al/page/{p}/",
         rss_urls=["https://javanews.al/feed/"]),

    dict(name="Patriotik Media", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4",
         rationale="SafeJournalists 2025: false claims against Faktoje; anonymous",
         domain="https://patriotikmedia.al",
         categories=["lajme","politike","aktualitet"],
         base_paginator="https://patriotikmedia.al/category/{cat}/page/{p}/",
         fallback_paginator="https://patriotikmedia.al/page/{p}/",
         rss_urls=["https://patriotikmedia.al/feed/"]),

    dict(name="Spotet", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T5",
         rationale="Tabloid; unverified content; no editorial board",
         domain="https://spotet.com",
         categories=["lajme","showbiz","kronika","politike"],
         base_paginator="https://spotet.com/category/{cat}/page/{p}/",
         fallback_paginator="https://spotet.com/page/{p}/",
         rss_urls=["https://spotet.com/feed/"]),

    # ── NEW: Albania unreliable additions ───────────────────────────────

    dict(name="Shqip", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T4",
         rationale="Documented politically aligned; unverified claims; anonymous editorial",
         domain="https://shqip.com",
         categories=["lajme","politike","kronika","bota"],
         base_paginator="https://shqip.com/category/{cat}/page/{p}/",
         fallback_paginator="https://shqip.com/page/{p}/",
         rss_urls=["https://shqip.com/feed/"]),

    dict(name="Pamfleti", label=1, label_name="UNRELIABLE", country="albania",
         dialect="tosk", evidence="T5",
         rationale="Satirical/fake news format; content shared as real; no disclaimer",
         domain="https://pamfleti.net",
         categories=["lajme","politike","kronika"],
         base_paginator="https://pamfleti.net/category/{cat}/page/{p}/",
         fallback_paginator="https://pamfleti.net/page/{p}/",
         rss_urls=["https://pamfleti.net/feed/"]),

    # ══ KOSOVO — RELIABLE ═══════════════════════════════════════════════
    # NOTE: Kosovo sources primarily use Gheg dialect features.
    # Modern Kosovo journalism increasingly uses standard Albanian.
    # Dialect tag reflects PRIMARY expected dialect, not exclusive.

    dict(name="RTK Live", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T2",
         rationale="Radio Television of Kosovo; public broadcaster; IMC-licensed; 200+ staff",
         domain="https://www.rtklive.com",
         categories=["lajme","politike","ekonomi","bota","kulture"],
         base_paginator="https://www.rtklive.com/category/{cat}/page/{p}/",
         fallback_paginator="https://www.rtklive.com/lajme/page/{p}/",
         link_selectors=[".entry-title a","h2 a","h3 a",".post-title a"],
         rss_urls=["https://www.rtklive.com/feed/"]),

    dict(name="Koha.net", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T2/T3",
         rationale="Koha Ditore online; most serious Kosovo newspaper per Eurozine",
         domain="https://www.koha.net",
         categories=["politike","ekonomi","bota","kulture","lajme"],
         base_paginator="https://www.koha.net/category/{cat}/page/{p}/",
         fallback_paginator="https://www.koha.net/page/{p}/",
         rss_urls=["https://www.koha.net/feed/"]),

    dict(name="Gazeta Express Kosovo", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T2/T3",
         rationale="Most-visited Kosovo portal; IMC-licensed",
         domain="https://www.gazetaexpress.com",
         categories=["lajme","politike","ekonomi","bota","sport"],
         base_paginator="https://www.gazetaexpress.com/category/{cat}/page/{p}/",
         fallback_paginator="https://www.gazetaexpress.com/page/{p}/",
         link_selectors=["h2.entry-title a","h3.entry-title a",".td-module-title a"],
         rss_urls=["https://www.gazetaexpress.com/feed/"]),

    dict(name="Kallxo", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T3",
         rationale="Kosovo primary fact-checking outlet; internationally funded; OCCRP partner",
         domain="https://kallxo.com",
         categories=["lajme","raporte","analiza","investigim"],
         base_paginator="https://kallxo.com/category/{cat}/page/{p}/",
         fallback_paginator="https://kallxo.com/page/{p}/",
         rss_urls=["https://kallxo.com/feed/"]),

    dict(name="Prishtina Insight", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T3",
         rationale="Investigative journalism; RSF and Freedom House cited",
         domain="https://prishtinainsight.com",
         categories=["news","analysis","politics","economy"],
         base_paginator="https://prishtinainsight.com/category/{cat}/page/{p}/",
         fallback_paginator="https://prishtinainsight.com/news/page/{p}/",
         rss_urls=["https://prishtinainsight.com/feed/"]),

    dict(name="Radio Free Europe Albanian", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T3",
         rationale="RFE/RL Albanian service; OCCRP partner; international standards",
         domain="https://www.evropaelire.org",
         is_wordpress=False,
         categories=["lajme","politike","ekonomi","bota","kosove"],
         base_paginator="https://www.evropaelire.org/z/688/page/{p}/",
         fallback_paginator="https://www.evropaelire.org/page/{p}/",
         link_selectors=[".media-block__title a","h3.title a","h2.title a"],
         rss_urls=["https://www.evropaelire.org/api/z_yqfuyovj/feed.rss"]),

    dict(name="KosovaPress", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T3",
         rationale="Kosovo's first news agency est.1999; multilingual wire service",
         domain="https://kosovapress.com",
         categories=["lajme","politike","ekonomi","bota","kulture"],
         base_paginator="https://kosovapress.com/category/{cat}/page/{p}/",
         fallback_paginator="https://kosovapress.com/page/{p}/",
         rss_urls=["https://kosovapress.com/feed/"]),

    # ── NEW: Kosovo reliable additions ──────────────────────────────────

    dict(name="Klan Kosova", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T2",
         rationale="Major Kosovo broadcaster; IMC-licensed; affiliate of Klan TV network",
         domain="https://klankosova.tv",
         categories=["lajme","politike","ekonomi","bota","kulture"],
         base_paginator="https://klankosova.tv/category/{cat}/page/{p}/",
         fallback_paginator="https://klankosova.tv/lajme/page/{p}/",
         rss_urls=["https://klankosova.tv/feed/"]),

    dict(name="Lajmi.net", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T2/T3",
         rationale="Kosovo's largest news portal; 10+ years; editorial board named",
         domain="https://lajmi.net",
         categories=["lajme","politike","ekonomi","bota","kulture","sport"],
         base_paginator="https://lajmi.net/category/{cat}/page/{p}/",
         fallback_paginator="https://lajmi.net/page/{p}/",
         link_selectors=["h2.entry-title a",".td-module-title a","h3 a"],
         rss_urls=["https://lajmi.net/feed/"]),

    dict(name="Insajderi", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T3",
         rationale="Kosovo investigative journalism; international funding; BIRN partner",
         domain="https://insajderi.com",
         categories=["lajme","investigim","politike","ekonomi"],
         base_paginator="https://insajderi.com/category/{cat}/page/{p}/",
         fallback_paginator="https://insajderi.com/page/{p}/",
         rss_urls=["https://insajderi.com/feed/"]),

    dict(name="T7 Kosovo", label=0, label_name="RELIABLE", country="kosovo",
         dialect="gheg", evidence="T2",
         rationale="IMC-licensed Kosovo broadcaster; established editorial structure",
         domain="https://t7.tv",
         categories=["lajme","politike","ekonomi","bota","shqiperi"],
         base_paginator="https://t7.tv/category/{cat}/page/{p}/",
         fallback_paginator="https://t7.tv/lajme/page/{p}/",
         rss_urls=["https://t7.tv/feed/"]),

    # ══ KOSOVO — UNRELIABLE ═════════════════════════════════════════════

    dict(name="Bota Sot", label=1, label_name="UNRELIABLE", country="kosovo",
         dialect="gheg", evidence="T4/T5",
         rationale="Pro-LDK affiliation; Eurozine Kosovo: false Reuters citation",
         domain="https://www.botasot.info",
         categories=["lajme","politike","bota","ekonomi","kronika"],
         base_paginator="https://www.botasot.info/category/{cat}/page/{p}/",
         fallback_paginator="https://www.botasot.info/page/{p}/",
         rss_urls=["https://www.botasot.info/feed/"]),

    dict(name="Infokusi", label=1, label_name="UNRELIABLE", country="kosovo",
         dialect="gheg", evidence="T5",
         rationale="Eurozine Kosovo 2017: republishing false stories; fake Reuters citation",
         domain="https://www.infokusi.com",
         categories=["lajme","politike","ekonomi","bota","kronika"],
         base_paginator="https://www.infokusi.com/category/{cat}/page/{p}/",
         fallback_paginator="https://www.infokusi.com/page/{p}/",
         rss_urls=["https://www.infokusi.com/feed/"]),

    dict(name="Periskopi", label=1, label_name="UNRELIABLE", country="kosovo",
         dialect="gheg", evidence="T5",
         rationale="Eurozine Kosovo 2017: clickbait and unverified content; no IMC",
         domain="https://periskopi.com",
         categories=["lajme","politike","bota","ekonomi","kronika"],
         base_paginator="https://periskopi.com/category/{cat}/page/{p}/",
         fallback_paginator="https://periskopi.com/page/{p}/",
         rss_urls=["https://periskopi.com/feed/"]),

    dict(name="Infopress Kosovo", label=1, label_name="UNRELIABLE", country="kosovo",
         dialect="gheg", evidence="T5",
         rationale="Multiple Kosovo media studies: fake news; politically affiliated",
         domain="https://www.infopress.net",
         categories=["lajme","politike","ekonomi","bota","kronika"],
         base_paginator="https://www.infopress.net/category/{cat}/page/{p}/",
         fallback_paginator="https://www.infopress.net/page/{p}/",
         rss_urls=["https://www.infopress.net/feed/"]),

    dict(name="Zeri Kosovo", label=1, label_name="UNRELIABLE", country="kosovo",
         dialect="gheg", evidence="T4",
         rationale="Documented 'George Washington was Albanian' falsely citing Reuters",
         domain="https://www.zeri.info",
         categories=["lajme","politike","bota","ekonomi","kronika"],
         base_paginator="https://www.zeri.info/category/{cat}/page/{p}/",
         fallback_paginator="https://www.zeri.info/page/{p}/",
         rss_urls=["https://www.zeri.info/feed/"]),

    dict(name="Kosova Sot", label=1, label_name="UNRELIABLE", country="kosovo",
         dialect="gheg", evidence="T5",
         rationale="Political affiliation; tabloid content; documented clickbait",
         domain="https://www.kosovasot.com",
         categories=["lajme","politike","ekonomi","bota","kronika"],
         base_paginator="https://www.kosovasot.com/category/{cat}/page/{p}/",
         fallback_paginator="https://www.kosovasot.com/page/{p}/",
         rss_urls=["https://www.kosovasot.com/feed/"]),

    # ── NEW: Kosovo unreliable additions ────────────────────────────────

    dict(name="Nacionale Kosovo", label=1, label_name="UNRELIABLE", country="kosovo",
         dialect="gheg", evidence="T4",
         rationale="Anonymous ownership; sensationalist headlines; no IMC registration",
         domain="https://nacionale.com",
         categories=["lajme","politike","bota","kronika"],
         base_paginator="https://nacionale.com/category/{cat}/page/{p}/",
         fallback_paginator="https://nacionale.com/page/{p}/",
         rss_urls=["https://nacionale.com/feed/"]),

    dict(name="24online Kosovo", label=1, label_name="UNRELIABLE", country="kosovo",
         dialect="gheg", evidence="T5",
         rationale="Clickbait format; tabloid content; no editorial accountability",
         domain="https://24online.net",
         categories=["lajme","politike","kronika","bota"],
         base_paginator="https://24online.net/category/{cat}/page/{p}/",
         fallback_paginator="https://24online.net/page/{p}/",
         rss_urls=["https://24online.net/feed/"]),
]

_reliable_n   = sum(1 for s in SOURCES if s["label"]==0)
_unreliable_n = sum(1 for s in SOURCES if s["label"]==1)
_alb_n        = sum(1 for s in SOURCES if s["country"]=="albania")
_kos_n        = sum(1 for s in SOURCES if s["country"]=="kosovo")

log.info("Sources: %d total  R=%d  U=%d  Albania=%d  Kosovo=%d",
         len(SOURCES), _reliable_n, _unreliable_n, _alb_n, _kos_n)


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 4 — Dialect-aware Albanian language detector      ║
# ║                                                          ║
# ║  Both Tosk (standard Albanian) and Gheg (Kosovo/MK)     ║
# ║  are valid and ACCEPTED. This cell:                     ║
# ║    1. Detects whether text is Albanian (either dialect)  ║
# ║    2. Tags the article with its detected dialect         ║
# ║    3. Never rejects an article for dialect alone         ║
# ║                                                          ║
# ║  Detection strategy:                                     ║
# ║    a) Diacritic check — ë or ç → almost certainly Tosk  ║
# ║    b) Gheg-specific tokens — asht/osht/qi/krejt/tue      ║
# ║    c) Shared Albanian function words — broad set         ║
# ║    d) Trigram fingerprint — Albanian char n-gram check   ║
# ╚══════════════════════════════════════════════════════════╝

# ── Shared Albanian function words (valid in both dialects) ─────────────
_ALB_SHARED = {
    "dhe","në","të","për","që","me","nga","një","ka","si","po","jo",
    "por","se","kjo","ky","ku","ose","nuk","edhe","ai","ajo","ata","ato",
    "do","pa","kur","duke","pasi","sipas","prej","deri","mes","gjatë",
    "pas","para","mbi","ndërsa","tha","deklaroi","sqaroi","konfirmoi",
    "njoftoi","raportoi","publikoi","kumtoi","qeveria","kuvendi","ministri",
    "shqipëri","kosovë","tiranë","prishtinë","shkodër","prizren",
}

# ── Tosk-specific (standard Albanian, primarily Albania) ────────────────
_TOSK_MARKERS = {
    "është","janë","ishin","kishte","kishin","nëse","nënë","çfarë",
    "gjithçka","sidoqoftë","megjithatë","gjithashtu","shtet","shteti",
    "qeveria","shqipërisë","kryeministri","bashkia","ekonomia",
    "zhvillim","arritje","zgjedhje","parlamenti","kushtetuta",
    "ndërkombëtar","bashkëpunim","investim","reformë",
}

# ── Gheg-specific (Kosovo / North Macedonia dialect) ────────────────────
# Modern Kosovo journalism often uses standard Albanian, but Gheg markers
# still appear frequently, especially in older articles and tabloids.
_GHEG_MARKERS = {
    # Copula (is/are) — most reliable Gheg signal
    "asht","osht","âsht",          # "janë" is shared Albanian — not a Gheg marker
    # Relativizer
    "qi",
    # Completive adverb
    "krejt",
    # Infinitive particle (Gheg uses "me" + verb, not "të" + subj.)
    "me ardh","me shku","me ba","me dhanë","me thanë","me pa",
    # Gerund
    "tue",
    # Vocabulary
    "veç","vlla","nana","baba","zotni","zoti",
    # Kosovo-specific political vocabulary
    "kosovës","prishtinës","kuvendi i kosovës","qeveria e kosovës",
    "republika e kosovës","uçk","pddk","ldk","vv","aak",
}

# ── Albanian characteristic bigram/trigram fingerprints ─────────────────
# These character sequences are highly distinctive of Albanian
_ALB_CHAR_NGRAMS = {
    "shq","ësh","një","ëse","rit","zhi","gjë","llë","ëll","uar",
    "uar","ura","tri","nit","rës","ëri","ëro","ari","rri","rrë",
    # Kosovo-specific
    "osov","ishtë","anit","onim",
}

def detect_language_and_dialect(text: str, word_count: int,
                                  expected_dialect: str = "tosk") -> Tuple[bool, str]:
    """
    Returns (is_albanian: bool, dialect: str).

    dialect is one of: 'tosk' | 'gheg' | 'mixed' | 'unknown'

    Rules (in order of certainty):
      1. Hard pass: ë or ç character present  → Albanian (likely Tosk or mixed)
      2. Hard pass: 3+ shared Albanian words  → Albanian
      3. Gheg check: 2+ Gheg markers         → Albanian (Gheg)
      4. Char n-gram: 3+ Albanian n-grams     → Albanian (unknown dialect)
      5. Long article (>300w) with 1+ markers → Accept (may be standard)
      6. Reject
    """
    if not text or word_count < 10:
        return False, "unknown"

    text_lower = text.lower()
    words      = set(re.findall(r"\b[a-zA-ZëçËÇâÂ]{2,}\b", text_lower))

    # ── Rule 1: diacritic presence ───────────────────────────────────
    has_diacritics = bool(re.search(r"[ëçËÇ]", text))

    # ── Rule 2: shared Albanian word overlap ─────────────────────────
    shared_hits = len(words & _ALB_SHARED)

    # ── Rule 3: Gheg-specific markers ───────────────────────────────
    gheg_hits = 0
    for marker in _GHEG_MARKERS:
        if " " in marker:
            gheg_hits += int(bool(re.search(r'\b' + re.escape(marker) + r'\b', text_lower)))
        else:
            gheg_hits += int(marker in words)

    # ── Rule 4: Tosk-specific markers ───────────────────────────────
    tosk_hits = len(words & _TOSK_MARKERS)

    # ── Rule 5: character n-gram fingerprint ─────────────────────────
    ngram_hits = sum(1 for ng in _ALB_CHAR_NGRAMS if ng in text_lower)

    # ── Decision: Albanian? ──────────────────────────────────────────
    is_albanian = (
        has_diacritics
        or shared_hits >= 3
        or gheg_hits   >= 2
        or ngram_hits  >= 3
        or (word_count >= 300 and (shared_hits >= 1 or gheg_hits >= 1))
    )

    if not is_albanian:
        return False, "unknown"

    # ── Decision: dialect ────────────────────────────────────────────
    if gheg_hits >= 2 and tosk_hits == 0 and not has_diacritics:
        dialect = "gheg"
    elif tosk_hits >= 2 and gheg_hits <= 1:
        dialect = "tosk"
    elif gheg_hits >= 1 and tosk_hits >= 1:
        dialect = "mixed"
    elif has_diacritics:
        dialect = "tosk"         # ë/ç strongly suggests Tosk/standard
    elif gheg_hits >= 1:
        dialect = "gheg"
    else:
        dialect = expected_dialect   # fall back to source's expected dialect

    return True, dialect


log.info("✅ Dialect-aware language detector ready")
log.info("   Tosk markers: %d | Gheg markers: %d | Shared: %d",
         len(_TOSK_MARKERS), len(_GHEG_MARKERS), len(_ALB_SHARED))


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 5 — HTTP session (CloudScraper)                   ║
# ╚══════════════════════════════════════════════════════════╝

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) "
    "Gecko/20100101 Firefox/124.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
]

SESSION = cloudscraper.create_scraper(
    browser={"browser":"chrome","platform":"windows","desktop":True},
    delay=3,
)
SESSION.headers.update({
    "Accept-Language":           "sq,sq-AL;q=0.9,en-US;q=0.7,en;q=0.5",
    "Accept":                    "text/html,application/xhtml+xml,*/*;q=0.8",
    "DNT":                       "1",
    "Upgrade-Insecure-Requests": "1",
})

_fetch_errors: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
_req_counter = 0
_req_lock    = threading.Lock()
_hash_lock   = threading.Lock()

def _log_fetch_error(url: str, reason: str):
    domain = urlparse(url).netloc
    _fetch_errors[domain][reason] += 1

def safe_get(url: str, retries: int = RETRIES,
             base_delay: float = 2.0, is_json: bool = False) -> Optional[requests.Response]:
    global _req_counter
    with _req_lock:
        _req_counter += 1
        if _req_counter % 20 == 0:
            SESSION.headers["User-Agent"] = random.choice(USER_AGENTS)

    headers = {"Accept":"application/json,*/*"} if is_json else {}

    for attempt in range(retries):
        try:
            r = SESSION.get(url, headers=headers, timeout=TIMEOUT,
                            allow_redirects=True)

            if r.status_code == 200:
                if not is_json:
                    body2k = r.text[:2000].lower()
                    js_wall = (
                        "challenge-platform" in body2k
                        or "__cf_chl_opt"     in body2k
                        or ("enable javascript" in body2k and len(r.text)<5000)
                    )
                    if js_wall:
                        _log_fetch_error(url, "js_challenge")
                        return None
                return r

            if r.status_code in (403,404,410,451):
                _log_fetch_error(url, f"http_{r.status_code}"); return None
            if r.status_code == 429:
                wait = min(60, 20 * (2 ** attempt))
                log.warning("  429 on %s — waiting %ds", url[:55], wait)
                time.sleep(wait); continue
            if r.status_code in (500,502,503,504):
                time.sleep(base_delay*(2**attempt)+random.uniform(0,1)); continue
            _log_fetch_error(url, f"http_{r.status_code}"); return None

        except requests.exceptions.Timeout:
            _log_fetch_error(url,"timeout")
            time.sleep(base_delay*(2**attempt))
        except requests.exceptions.ConnectionError:
            _log_fetch_error(url,"connection_error")
            time.sleep(base_delay*(attempt+1))
        except Exception as e:
            _log_fetch_error(url,"exception")
            log.debug("safe_get error %s: %s", url, e); break

    _log_fetch_error(url,"max_retries"); return None

log.info("✅ CloudScraper session ready")


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 6 — Text cleaning + normalization                 ║
# ║                                                          ║
# ║  Handles both Tosk and Gheg text without normalizing    ║
# ║  dialect-specific forms — dialect tags are preserved    ║
# ║  for analysis. Only structural noise is removed.        ║
# ╚══════════════════════════════════════════════════════════╝

# Patterns to remove (language-agnostic structural noise)
_BOILERPLATE = re.compile(
    r"(save my name[\s,]+email[\s,]+and\s+website.*?(?:comment\.|$)"
    r"|leave a reply.*?(?:published\.?|$)"
    r"|cancel reply.*?(?:published\.?|$)"
    r"|required fields are marked.*?(?:\.|$)"
    r"|email address will not be published.*?(?:\.|$)"
    r"|(?:comment\s+)?name\s+email\s+website(?:\s+comment)?"
    r"|next\s+post\s+→|←\s+previous\s+post"
    r"|read\s+more|related\s+articles?|see\s+also"
    r"|follow\s+us|subscribe|newsletter"
    r"|advertisement|sponsored)",
    re.IGNORECASE | re.DOTALL,
)
_WHITESPACE  = re.compile(r"\s+")
_MULTI_PUNCT = re.compile(r"([!?.]){3,}")
_HTML_ENT    = re.compile(r"&[a-zA-Z]+;|&#\d+;")

def clean_text(text: str) -> str:
    """Remove structural noise. Preserve Albanian diacritics and dialect forms."""
    if not text:
        return ""
    text = _HTML_ENT.sub(" ", text)
    text = _BOILERPLATE.sub(" ", text)
    text = _MULTI_PUNCT.sub(r"\1\1", text)    # max 2 consecutive same punct
    text = _WHITESPACE.sub(" ", text).strip()
    return text

def body_hash(text: str) -> str:
    # Word-level window skipping the first 10 words (leads vary on syndicated articles).
    # Words 10-160 are almost always identical for wire-service copies.
    words = re.sub(r"[^\w\sëçËÇ]", "", text.lower()).split()
    core  = " ".join(words[10:160]) if len(words) > 25 else " ".join(words)
    return hashlib.md5(core.encode("utf-8")).hexdigest()

log.info("✅ Text cleaning ready  (dialect forms preserved)")


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 7 — URL utilities + link extraction               ║
# ╚══════════════════════════════════════════════════════════╝

SKIP_URLS = re.compile(
    r"\.(jpg|jpeg|png|gif|webp|mp4|mp3|pdf|zip|rar|exe|css|js)"
    r"|/(tag|tags|author|about|contact|privacy|adverti|sitemap"
    r"|wp-content|wp-admin|feed|rss|page/1$)",
    re.IGNORECASE,
)

LINK_SELECTORS_ALL = [
    "h2.entry-title a","h3.entry-title a","h1.entry-title a",".entry-title a",
    ".td-module-title a",".tdb-title-text a",".td_module_wrap .td-module-title a",
    ".jeg_post_title a",".jeg_headline_title a",
    ".post-title a",".article-title a",".news-title a",".item-title a",
    "article h1 a","article h2 a","article h3 a",
    ".lajm-title a",".title-article a",".news_title a",".headline a",
    "h2 a[href*='/20']","h3 a[href*='/20']",
    "h2 a[href*='/lajme/']","h2 a[href*='/aktualitet/']",
    "h3 a[href*='/lajme/']","h3 a[href*='/aktualitet/']",
    "h2 a[href*='/politike/']","h3 a[href*='/politike/']",
    # Kosovo-specific selectors
    "h2 a[href*='/lajmi/']","h3 a[href*='/kosove/']",
    ".article-wrap h2 a",".news-item h3 a",".story h2 a",
]

CONTENT_SELECTORS_ALL = [
    "[itemprop='articleBody']","[itemprop='description']",
    ".td-post-content",".tdb-block-inner",".jeg_content",
    ".entry-content",".post-content",".article-content",".article__content",
    ".article-body",".story-content",".content-inner",".post-body",
    ".single-content",".main-content",".body-content",".news-content",
    ".permbajtja",".lajmi-permbajtja",".teksti",".content-article",
    "article .content","article section",".post-full-content",
    # Kosovo-specific
    ".article-text",".news-text",".lajm-teksti",".entry-text",
]

# Category slugs that indicate opinion/editorial content (not straight news)
OPINION_CATEGORIES = {
    "opinion","analiza","koment","editorial","perspektiva",
    "kolumna","mendim","analize","opinionet","blog","editorial",
}

# Author byline selectors (tried in order)
AUTHOR_SELECTORS = [
    "[itemprop='author'] [itemprop='name']",
    ".td-post-author-name a", ".jeg_meta_author a",
    ".author-name a", ".post-author a",
    "span.author a", "[rel='author']",
    ".byline a", ".article-author a",
    ".author a", ".meta-author a",
]

def _score_url(url: str, base_domain: str) -> int:
    """Score a URL's likelihood of being an article (higher = more likely)."""
    score = 0
    path  = urlparse(url).path.lower()
    base_domain = base_domain.replace("www.", "")          # normalise callers that pass netloc with www.
    url_netloc  = urlparse(url).netloc.replace("www.", "")
    if url_netloc != base_domain and not url_netloc.endswith("." + base_domain):
        return -1
    if SKIP_URLS.search(url):   return -1
    if len(path) < 6:           return 0
    # Date patterns
    if re.search(r"/20\d{2}/",      path): score += 3
    if re.search(r"/\d{4}-\d{2}-",  path): score += 3
    # News category slugs
    for slug in ["lajme","aktualitet","politike","ekonomi","kronika","bota",
                  "lajmi","kosove","shqiperi","investigim","analiza"]:
        if f"/{slug}/" in path: score += 2; break
    # Reasonable path depth
    parts = [p for p in path.split("/") if p]
    if 2 <= len(parts) <= 6: score += 1
    if len(path) > 30: score += 1
    return score

def extract_links_from_page(soup: BeautifulSoup, source: dict,
                              base_url: str, selectors: list, seen: set) -> List[str]:
    base_domain = urlparse(source["domain"]).netloc.replace("www.","")
    found, fset = [], set()
    for sel in selectors:
        try:
            for el in soup.select(sel):
                href = el.get("href", el.get("data-href","")).strip()
                if not href: continue
                if href.startswith("//"): href = "https:" + href
                elif href.startswith("/"): href = source["domain"].rstrip("/") + href
                elif not href.startswith("http"): href = urljoin(base_url, href)
                hc = href.split("?")[0].split("#")[0].rstrip("/")
                if hc in fset or hc in seen: continue
                if _score_url(hc, base_domain) < 1: continue
                fset.add(hc); found.append(hc)
        except Exception: continue
    return found

def extract_links_heuristic(soup: BeautifulSoup, source: dict,
                              base_url: str, seen: set) -> List[str]:
    base_domain = urlparse(source["domain"]).netloc.replace("www.","")
    groups: Dict[str, List[str]] = defaultdict(list)
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith("//"): href = "https:" + href
        elif href.startswith("/"): href = source["domain"].rstrip("/") + href
        elif not href.startswith("http"): href = urljoin(base_url, href)
        hc = href.split("?")[0].split("#")[0].rstrip("/")
        if hc in seen: continue
        s = _score_url(hc, base_domain)
        if s >= 2:
            parts = urlparse(hc).path.strip("/").split("/")
            groups[parts[0] if parts else "root"].append(hc)
    result, seen_local = [], set()
    for g in groups.values():
        for u in g[:60]:
            if u not in seen_local:
                seen_local.add(u); result.append(u)
    return result

log.info("✅ Link extraction utilities ready")


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 8 — Article content extraction                    ║
# ╚══════════════════════════════════════════════════════════╝

def extract_title(soup: BeautifulSoup) -> str:
    for sel in ["h1.entry-title","h1.post-title","h1.article-title",
                ".td-post-title h1","[itemprop='headline']",
                ".jeg_post_title","article h1","h1"]:
        el = soup.select_one(sel)
        if el and len(el.get_text(strip=True)) > 5:
            return el.get_text(strip=True)
    if soup.title:
        t = re.sub(r"\s*[|\-–—·]\s*[^|\-–—·]{3,50}$","",
                   soup.title.get_text(strip=True)).strip()
        if len(t) > 5: return t
    return ""

def extract_body(soup: BeautifulSoup, source: dict) -> str:
    selectors = source.get("content_selectors",[]) + CONTENT_SELECTORS_ALL
    for sel in selectors:
        try:
            el = soup.select_one(sel)
            if not el: continue
            for noise in el.select(
                "nav,.related,.share,.social,script,style,aside,"
                ".advertisement,.ad,.ads,.widget,.sidebar,.comments,"
                ".td-a-rec,.td-recommended,.jeg_related,[class*='advert'],"
                "[id*='advert'],[class*='sponsor'],noscript,"
                ".comment-form,.reply-link,.post-navigation"):
                noise.decompose()
            paras = [p.get_text(separator=" ",strip=True)
                     for p in el.find_all(["p","div"],recursive=True)
                     if len(p.get_text(strip=True)) >= 40
                     and len(p.find_all("a")) <= 4]
            body = " ".join(paras)
            if len(body) >= 250: return body
        except Exception: continue
    # Fallback: all <p> tags
    return " ".join(p.get_text(separator=" ",strip=True)
                    for p in soup.find_all("p")
                    if len(p.get_text(strip=True)) >= 40)

def extract_pub_date(soup: BeautifulSoup) -> str:
    for prop in ["article:published_time","datePublished","pubdate",
                  "og:updated_time","article:modified_time"]:
        tag = (soup.find("meta",property=prop)
               or soup.find("meta",attrs={"name":prop})
               or soup.find("time",attrs={"itemprop":prop}))
        if tag:
            d = tag.get("content",tag.get("datetime",""))
            if d and len(d) >= 10: return d[:10]
    for t in soup.find_all("time"):
        d = t.get("datetime","")
        if d and len(d) >= 10: return d[:10]
    # Try JSON-LD
    for script in soup.find_all("script",type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
            for key in ["datePublished","dateCreated","dateModified"]:
                if key in data and len(str(data[key])) >= 10:
                    return str(data[key])[:10]
        except Exception: pass
    return ""

def extract_author(soup: BeautifulSoup) -> str:
    for sel in AUTHOR_SELECTORS:
        el = soup.select_one(sel)
        if el:
            author = el.get_text(strip=True)
            if author and 2 < len(author) < 80:
                return author
    # JSON-LD fallback
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
            author = data.get("author", {})
            if isinstance(author, dict):
                name = author.get("name", "")
            elif isinstance(author, list):
                name = author[0].get("name", "") if author else ""
            else:
                name = ""
            if name and len(name) < 80:
                return name
        except Exception:
            pass
    return ""

log.info("✅ Content extractors ready")


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 9 — WP REST API layer (layer 0)                   ║
# ╚══════════════════════════════════════════════════════════╝

WP_NEWS_SLUGS = {
    "aktualitet","lajme","politike","ekonomi","kronika","bota",
    "shqiperi","shoqeri","news","politics","economy","world",
    "kosove","analiza","investigim","sport","kulture","opinion",
    "breaking","top-lajme","top-news","te-fundit","tjeter",
    # Kosovo-specific
    "kosova","lajmi","raporte","investigime","perspektiva",
}

def _wp_probe(domain: str) -> Optional[str]:
    base = domain.rstrip("/")
    for url, key in [
        (base+"/wp-json/",                                    "/wp-json/wp/v2"),
        (base+"/wp-json/wp/v2/posts?per_page=1&_fields=id",  "/wp-json/wp/v2"),
        (base+"/index.php?rest_route=/wp/v2/posts&per_page=1","INDEX_PHP"),
    ]:
        r = safe_get(url, is_json=True)
        if r is None: continue
        try:
            d = r.json()
            if isinstance(d,dict) and "wp/v2" in d.get("namespaces",[]): return "/wp-json/wp/v2"
            if isinstance(d,list): return key
            if isinstance(d,dict) and d.get("code")=="rest_forbidden": return None
        except Exception: continue
    return None

def _wp_cat_ids(domain: str, slug: str) -> Tuple[str, Dict[int, str]]:
    """Returns (comma-separated news cat IDs, {cat_id: slug} mapping)."""
    if slug=="INDEX_PHP":
        url = domain.rstrip("/")+"/index.php?rest_route=/wp/v2/categories&per_page=100"
    else:
        url = domain.rstrip("/")+slug+"/categories?per_page=100&_fields=id,slug"
    r = safe_get(url, is_json=True)
    if r is None: return "", {}
    try:
        cats = r.json()
        if not isinstance(cats,list): return "", {}
        cat_map = {c["id"]: c.get("slug","") for c in cats if "id" in c}
        matched = [str(c["id"]) for c in cats
                   if c.get("slug","").lower() in WP_NEWS_SLUGS]
        return ",".join(matched), cat_map
    except Exception: return "", {}

def wp_api_fetch(source: dict, seen_urls: set, seen_hashes: set,
                  max_posts: int = 600) -> List[dict]:
    domain = source["domain"]
    slug   = _wp_probe(domain)
    if slug is None:
        log.info("    [%s] WP API not available", source["name"]); return []

    log.info("    [%s] WP API found (%s)", source["name"], slug)
    cat_str, cat_id_map = _wp_cat_ids(domain, slug)
    records, page = [], 1

    while len(records) < max_posts:
        if slug == "INDEX_PHP":
            url = (domain.rstrip("/")+
                   f"/index.php?rest_route=/wp/v2/posts"
                   f"&per_page={WP_API_PER_PAGE}&page={page}"
                   f"&_fields=id,date,link,title,content,excerpt,_embedded"
                   f"&_embed=author&orderby=date&order=desc")
        else:
            url = (domain.rstrip("/")+slug+
                   f"/posts?per_page={WP_API_PER_PAGE}&page={page}"
                   f"&_fields=id,date,link,title,content,excerpt,_embedded"
                   f"&_embed=author&orderby=date&order=desc")
        if cat_str:
            url += f"&categories={cat_str}"

        r = safe_get(url, is_json=True)
        if r is None: break
        try: posts = r.json()
        except Exception: break
        if not isinstance(posts,list) or not posts: break

        total_pages = int(r.headers.get("X-WP-TotalPages",999))

        for post in posts:
            try:
                url_art  = post.get("link","").strip().rstrip("/")
                if not url_art or url_art in seen_urls: continue

                title_html = post.get("title",{}).get("rendered","")
                body_html  = (post.get("content",{}).get("rendered","") or
                              post.get("excerpt",{}).get("rendered",""))
                date_str   = post.get("date","")[:10]

                # Author from _embedded (present when ?_embed was added to request)
                author = ""
                embedded = post.get("_embedded", {})
                if embedded:
                    authors = embedded.get("author", [])
                    if authors and isinstance(authors, list):
                        author = authors[0].get("name", "")

                title = BeautifulSoup(title_html,"lxml").get_text(strip=True)
                body  = BeautifulSoup(body_html, "lxml").get_text(separator=" ",strip=True)

                if not title or not body: continue

                body_clean  = clean_text(body)
                title_clean = clean_text(title)
                wc          = len(body_clean.split())

                if wc < MIN_WORD_COUNT:
                    audit_drop(url_art, source["name"], f"short_{wc}w"); continue

                unique_v = len(set(body_clean.lower().split()))
                if unique_v < MIN_UNIQUE_VOCAB:
                    audit_drop(url_art, source["name"], f"low_vocab_{unique_v}"); continue

                is_alb, dialect = detect_language_and_dialect(
                    body_clean + " " + title_clean, wc,
                    expected_dialect=source["dialect"])

                if not is_alb:
                    audit_drop(url_art, source["name"], "not_albanian"); continue

                h = body_hash(body_clean)
                with _hash_lock:
                    if h in seen_hashes:
                        audit_drop(url_art, source["name"], "near_dup"); continue
                    seen_hashes.add(h)

                post_cat_ids = post.get("categories", [])
                category = next(
                    (cat_id_map.get(cid, "") for cid in post_cat_ids if cid in cat_id_map), ""
                )
                is_opinion = any(
                    cat_id_map.get(cid, "").lower() in OPINION_CATEGORIES
                    for cid in post_cat_ids
                )

                records.append(_build_record(
                    title, title_clean, body_clean,
                    url_art, date_str, wc, dialect, source,
                    author=author, category=category,
                    scrape_method="wp_api", is_opinion=is_opinion,
                ))
                seen_urls.add(url_art)

            except Exception: continue

        if page >= total_pages: break
        page += 1
        time.sleep(random.uniform(*PAGE_DELAY))

    log.info("    [%s] WP API → %d articles", source["name"], len(records))
    return records

log.info("✅ WP REST API layer ready")


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 10 — RSS + Sitemap layers                         ║
# ╚══════════════════════════════════════════════════════════╝

def scrape_rss(source: dict, seen_urls: set) -> List[str]:
    links = []
    for rss_url in source.get("rss_urls",[]):
        r = safe_get(rss_url)
        if r is None: continue
        try:
            root = ET.fromstring(r.content)
            domain_netloc = urlparse(source["domain"]).netloc
            # RSS 2.0: <item><link>
            for item in root.iter("item"):
                link = (item.findtext("link") or "").strip()
                if link and link not in seen_urls:
                    hc = link.split("?")[0].rstrip("/")
                    if _score_url(hc, domain_netloc) >= 1:
                        links.append(hc)
            # Atom: <entry><link href="..."/>
            atom_ns = "http://www.w3.org/2005/Atom"
            for entry in root.iter(f"{{{atom_ns}}}entry"):
                link_el = entry.find(f"{{{atom_ns}}}link")
                link = (link_el.get("href","") if link_el is not None else "").strip()
                if link and link not in seen_urls:
                    hc = link.split("?")[0].rstrip("/")
                    if _score_url(hc, domain_netloc) >= 1:
                        links.append(hc)
        except Exception: pass
    return list(dict.fromkeys(links))

def _sitemap_locs(root: ET.Element, tag_pattern: str) -> List[ET.Element]:
    """Find <loc> elements under tag_pattern, trying 3 namespace strategies."""
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    # 1. Standard namespace
    results = root.findall(f".//sm:{tag_pattern}/sm:loc", ns)
    if results:
        return results
    # 2. Wildcard namespace (sites that omit or alter the namespace URI)
    try:
        results = root.findall(f".//{{{tag_pattern}}}" ) or \
                  root.findall(f".//*[local-name()='{tag_pattern}']/*[local-name()='loc']")
    except Exception:
        pass
    # 3. Bare (no namespace at all)
    results = results or root.findall(f".//{tag_pattern}/loc")
    return results or []

def _extract_loc_text(el: ET.Element) -> str:
    return (el.text or "").strip()

def scrape_sitemap(source: dict, seen_urls: set) -> List[str]:
    links      = []
    base_url   = source["domain"].rstrip("/")
    domain_net = urlparse(source["domain"]).netloc
    urls_to_try = [
        source.get("sitemap", base_url + "/sitemap.xml"),
        base_url + "/sitemap_index.xml",
        base_url + "/news-sitemap.xml",
        base_url + "/post-sitemap.xml",
        base_url + "/sitemap-news.xml",
    ]

    def _collect(content: bytes, depth: int = 0) -> None:
        if depth > 4:
            return
        try:
            root = ET.fromstring(content)
            ns   = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
            # Sitemap index → recurse into child sitemaps
            for strategy in [
                lambda r: r.findall(".//sm:sitemap/sm:loc", ns),
                lambda r: r.findall(".//{*}sitemap/{*}loc"),
                lambda r: r.findall(".//sitemap/loc"),
            ]:
                sub_locs = strategy(root)
                if sub_locs:
                    for loc_el in sub_locs:
                        if len(links) >= MAX_SITEMAP_LINKS:
                            break
                        sub_url = (loc_el.text or "").strip()
                        if not sub_url: continue
                        sub_r = safe_get(sub_url)
                        if sub_r:
                            _collect(sub_r.content, depth + 1)
                    break
            # Plain article URLs
            for strategy in [
                lambda r: r.findall(".//sm:url/sm:loc", ns),
                lambda r: r.findall(".//{*}url/{*}loc"),
                lambda r: r.findall(".//url/loc"),
            ]:
                url_locs = strategy(root)
                if url_locs:
                    for loc_el in url_locs:
                        if len(links) >= MAX_SITEMAP_LINKS:
                            break
                        u = (loc_el.text or "").strip()
                        if u and u not in seen_urls and _score_url(u, domain_net) >= 1:
                            links.append(u)
                    break
        except Exception:
            pass

    tried_first = False
    for surl in urls_to_try:
        r = safe_get(surl)
        if r is None: continue
        before = len(links)
        _collect(r.content)
        if links and not tried_first:
            tried_first = True
            continue   # always try the next fallback in case it adds more (e.g. news-sitemap)
        if tried_first and len(links) > before:
            continue   # another sitemap added new links — keep going
        if tried_first:
            break      # no new links from this fallback — stop

    return list(dict.fromkeys(links))

log.info("✅ RSS + Sitemap layers ready")


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 11 — Article fetcher + record builder             ║
# ╚══════════════════════════════════════════════════════════╝

MAX_BODY_WORDS = 1500   # truncate raw body to prevent downstream bloat

def _build_record(
    title: str, title_clean: str, body_clean: str,
    url: str, pub_date: str, word_count: int, dialect: str, source: dict,
    author: str = "", category: str = "",
    scrape_method: str = "html", is_opinion: bool = False,
) -> dict:
    # Truncate body at MAX_BODY_WORDS (XLM-RoBERTa uses 512 tokens anyway)
    words = body_clean.split()
    if len(words) > MAX_BODY_WORDS:
        body_clean = " ".join(words[:MAX_BODY_WORDS])
        word_count = MAX_BODY_WORDS

    return {
        "article_id":    hashlib.md5(url.encode()).hexdigest()[:16],
        "url":           url,
        "source":        source["name"],
        "label":         source["label"],
        "label_name":    source["label_name"],
        "country":       source["country"],
        "dialect":       dialect,
        "evidence":      source["evidence"],
        "rationale":     source["rationale"],
        "category":      category,
        "is_opinion":    int(is_opinion),
        "scrape_method": scrape_method,
        "author":        author,
        "title":         title,
        "title_clean":   title_clean,
        "body_clean":    body_clean,
        "body_hash":     body_hash(body_clean),
        "pub_date":      pub_date,
        "word_count":    word_count,
        "unique_vocab":  len(set(body_clean.lower().split())),
        "char_count":    len(body_clean),
        "scraped_at":    datetime.now(timezone.utc).isoformat()[:19],
    }

MIN_UNIQUE_VOCAB = 40   # articles with fewer unique tokens are likely boilerplate

def fetch_article(
    url: str, source: dict, seen_hashes: set,
    category: str = "", scrape_method: str = "html",
) -> Optional[dict]:
    r = safe_get(url)
    if r is None: return None
    try:
        html = r.content.decode("utf-8", errors="replace")
        soup = BeautifulSoup(html, "lxml")

        title = extract_title(soup)
        body  = extract_body(soup, source)

        if not title or len(title) < 5:
            audit_drop(url, source["name"], "no_title"); return None
        if not body or len(body) < 300:
            audit_drop(url, source["name"], f"short_body_{len(body)}c"); return None

        body_clean  = clean_text(body)
        title_clean = clean_text(title)
        wc          = len(body_clean.split())

        if wc < MIN_WORD_COUNT:
            audit_drop(url, source["name"], f"short_{wc}w"); return None

        unique_v = len(set(body_clean.lower().split()))
        if unique_v < MIN_UNIQUE_VOCAB:
            audit_drop(url, source["name"], f"low_vocab_{unique_v}"); return None

        is_alb, dialect = detect_language_and_dialect(
            body_clean + " " + title_clean, wc,
            expected_dialect=source["dialect"])

        if not is_alb:
            audit_drop(url, source["name"], "not_albanian"); return None

        h = body_hash(body_clean)
        with _hash_lock:
            if h in seen_hashes:
                audit_drop(url, source["name"], "near_dup"); return None
            seen_hashes.add(h)

        pub_date   = extract_pub_date(soup)
        author     = extract_author(soup)
        is_opinion = category.lower() in OPINION_CATEGORIES

        return _build_record(
            title, title_clean, body_clean,
            url, pub_date, wc, dialect, source,
            author=author, category=category,
            scrape_method=scrape_method, is_opinion=is_opinion,
        )
    except Exception as e:
        log.debug("fetch_article error %s: %s", url, e); return None

log.info("✅ Article fetcher ready  min_words=%d", MIN_WORD_COUNT)


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 12 — Checkpoints + balance controller             ║
# ╚══════════════════════════════════════════════════════════╝

def load_seen_urls() -> set:
    if SEEN_FILE.exists():
        with open(SEEN_FILE) as f: return set(json.load(f))
    if MASTER_CSV.exists():
        try: return set(pd.read_csv(MASTER_CSV,usecols=["url"])["url"].tolist())
        except Exception: pass
    return set()

def save_seen_urls(seen: set):
    with open(SEEN_FILE,"w") as f: json.dump(list(seen),f)

def load_seen_hashes() -> set:
    if HASH_FILE.exists():
        with open(HASH_FILE) as f: return set(json.load(f))
    return set()

def save_seen_hashes(hashes: set):
    with open(HASH_FILE,"w") as f: json.dump(list(hashes),f)

def append_to_master(records: List[dict]) -> int:
    """Append new records directly — O(1) per source. Call dedup_master() once at the end."""
    if not records: return 0
    df_new = pd.DataFrame(records)
    write_header = not MASTER_CSV.exists()
    df_new.to_csv(MASTER_CSV, mode="a", header=write_header, index=False, encoding="utf-8")
    return len(records)

def dedup_master() -> int:
    """One-time cross-source deduplication pass. Call after all sources are scraped."""
    if not MASTER_CSV.exists(): return 0
    df_all = pd.read_csv(MASTER_CSV, low_memory=False)
    before = len(df_all)

    # 1. Exact URL dedup
    df_all = df_all.drop_duplicates(subset=["url"], keep="first")

    # 2. Cross-source body dedup — reliable preferred (label 0 sorts first)
    if "body_hash" in df_all.columns:
        df_all = df_all.sort_values("label").drop_duplicates(
            subset=["body_hash"], keep="first"
        )

    # 3. Cross-source title+date dedup — same headline same day = same story
    if "title_clean" in df_all.columns and "pub_date" in df_all.columns:
        df_all["_tkey"] = df_all["title_clean"].str.lower().str.strip()
        df_all = df_all.sort_values("label").drop_duplicates(
            subset=["_tkey", "pub_date"], keep="first"
        )
        df_all = df_all.drop(columns=["_tkey"])

    dropped = before - len(df_all)
    if dropped > 0:
        log.info("  dedup_master: removed %d cross-source near-dups", dropped)

    df_all = df_all.reset_index(drop=True)
    df_all.to_csv(MASTER_CSV, index=False, encoding="utf-8")
    return len(df_all)

class BalanceController:
    def __init__(self):
        self.counts = {0:0, 1:0}
        if STATS_FILE.exists():
            with open(STATS_FILE) as f:
                self.counts = {int(k):v for k,v in json.load(f).items()}

    def save(self):
        with open(STATS_FILE,"w") as f: json.dump(self.counts,f)

    def add(self, label: int, n: int):
        self.counts[label] = self.counts.get(label,0) + n; self.save()

    def cap_for(self, label: int) -> int:
        r = self.counts.get(0,0); u = self.counts.get(1,0)
        if label==0 and u>0 and r > u*1.2:
            return PER_SOURCE_CAP_RELIABLE // 2     # slow down reliable
        if label==1 and r>0 and u > r*1.2:
            return PER_SOURCE_CAP_UNRELIABLE // 2   # slow down unreliable
        return PER_SOURCE_CAP_DEFAULT

    def status(self) -> str:
        r = self.counts.get(0,0); u = self.counts.get(1,0)
        ratio = f"{r/u:.2f}" if u>0 else "∞"
        bal   = "✅ balanced" if u>0 and r/u<1.2 else "⚠ imbalanced"
        return f"RELIABLE={r:,}  UNRELIABLE={u:,}  R:U={ratio}  {bal}"

BALANCE = BalanceController()
log.info("✅ Checkpoints + balance ready  %s", BALANCE.status())


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 13 — Per-source scraper (all 4 layers)            ║
# ╚══════════════════════════════════════════════════════════╝

def scrape_one_source(source: dict, seen_urls: set, seen_hashes: set) -> List[dict]:
    name      = source["name"]
    cap       = BALANCE.cap_for(source["label"])
    records   = []
    local_seen= set(seen_urls)
    ckpt      = CKPT_DIR / f"src_{re.sub(r'[^a-zA-Z0-9]','_',name)}.csv"

    # ── Resume checkpoint ──────────────────────────────────────────────
    if ckpt.exists():
        try:
            df_c = pd.read_csv(ckpt)
            records = df_c.to_dict("records")
            local_seen.update(df_c["url"].tolist())
            log.info("  [%s] Resumed %d articles from checkpoint", name, len(records))
        except Exception: pass

    if len(records) >= cap:
        log.info("  [%s] At cap (%d). Skipping.", name, cap); return records

    # (url, category, scrape_method) — category enables is_opinion detection downstream
    candidate_urls: List[Tuple[str, str, str]] = []

    def _cand_url_set() -> set:
        return {item[0] for item in candidate_urls}

    # ── Layer 0: WP REST API ───────────────────────────────────────────
    if len(records) < cap and source.get("is_wordpress", True):
        wp_recs = wp_api_fetch(source, local_seen, seen_hashes,
                                max_posts=min(cap-len(records), 600))
        if wp_recs:
            records.extend(wp_recs[:cap-len(records)])
            local_seen.update(r["url"] for r in wp_recs)
            pd.DataFrame(records).to_csv(ckpt, index=False, encoding="utf-8")
            if len(records) >= cap:
                log.info("  [%s] ✔ Done via WP API — %d articles", name, len(records))
                return records

    # ── Layer 1: RSS ───────────────────────────────────────────────────
    if len(records) < cap:
        rss = scrape_rss(source, local_seen)
        if rss:
            log.info("  [%s] RSS → %d links", name, len(rss))
            candidate_urls.extend((u, "", "rss") for u in rss)

    # ── Layer 2: Sitemap (full crawl, no page limit) ───────────────────
    if len(records) + len(candidate_urls) < cap:
        sm = scrape_sitemap(source, local_seen | _cand_url_set())
        if sm:
            log.info("  [%s] Sitemap → %d links", name, len(sm))
            candidate_urls.extend((u, "", "sitemap") for u in sm)

    # ── Layer 3: HTML pagination (category-aware) ──────────────────────
    if len(records) + len(candidate_urls) < cap:
        # Build (page_url, category) pairs so category is propagated to articles
        pages: List[Tuple[str, str]] = []
        cats = source.get("categories", [])
        if cats and "{cat}" in source.get("base_paginator", ""):
            for cat in cats:
                for p in range(1, MAX_PAGES + 1):
                    pages.append((source["base_paginator"].format(cat=cat, p=p), cat))
        for p in range(1, MAX_PAGES + 1):
            pages.append((source["fallback_paginator"].format(p=p), ""))

        # Dynamic selector detection — reuse the response in the crawl loop (no double-fetch)
        test_url  = source["fallback_paginator"].format(p=1)
        test_r    = safe_get(test_url)
        working_selectors = list(source.get("link_selectors", []))
        _cached: Dict[str, requests.Response] = {}
        if test_r:
            _cached[test_url] = test_r
            test_soup = BeautifulSoup(test_r.text, "lxml")
            base_d    = urlparse(source["domain"]).netloc.replace("www.", "")
            for sel in LINK_SELECTORS_ALL:
                try:
                    els = test_soup.select(sel)
                    if any(base_d in (e.get("href", "")) for e in els):
                        if sel not in working_selectors:
                            working_selectors.append(sel)
                except Exception:
                    pass

        empty, done = 0, set()
        for purl, page_cat in pages:
            needed = cap - len(records) - len(candidate_urls)
            if needed <= 0: break
            if purl in done: continue
            done.add(purl)

            r = _cached.pop(purl, None) or safe_get(purl)
            if r is None:
                empty += 1
                if empty >= MAX_EMPTY_STREAK: break
                time.sleep(random.uniform(*PAGE_DELAY)); continue

            current_seen = local_seen | _cand_url_set()
            soup  = BeautifulSoup(r.text, "lxml")
            links = extract_links_from_page(soup, source, purl,
                                             working_selectors, current_seen)
            if not links:
                links = extract_links_heuristic(soup, source, purl, current_seen)
            if not links:
                empty += 1
                if empty >= MAX_EMPTY_STREAK: break
                time.sleep(random.uniform(*PAGE_DELAY)); continue

            empty = 0
            candidate_urls.extend((u, page_cat, "html") for u in links)
            log.info("  [%s] HTML p%s [%s] → %d links | total: %d",
                     name, purl.split("/")[-2], page_cat or "?",
                     len(links), len(candidate_urls))
            time.sleep(random.uniform(*PAGE_DELAY))

    # ── Parallel article fetch ─────────────────────────────────────────
    # Dedup by URL while preserving category/method from first encounter
    seen_c: set = set()
    deduped: List[Tuple[str, str, str]] = []
    for u, cat, method in candidate_urls:
        if u not in seen_c:
            seen_c.add(u)
            deduped.append((u, cat, method))

    needed = cap - len(records)

    if deduped and needed > 0:
        log.info("  [%s] Fetching %d candidates (workers=%d)...",
                 name, len(deduped), PARALLEL_WORKERS)

        def _task(item: Tuple[str, str, str]):
            u, cat, method = item
            time.sleep(random.uniform(*ARTICLE_DELAY))
            return fetch_article(u, source, seen_hashes,
                                  category=cat, scrape_method=method)

        with ThreadPoolExecutor(max_workers=PARALLEL_WORKERS) as ex:
            futures = {ex.submit(_task, item): item
                       for item in deduped
                       if item[0] not in local_seen and len(records) < cap}

            with tqdm(total=min(len(futures), needed),
                      desc=f"  {name[:28]}", unit="art", leave=False) as pb:
                for fut in as_completed(futures):
                    if len(records) >= cap:
                        for f in futures:
                            f.cancel()
                        break
                    item = futures[fut]
                    local_seen.add(item[0])
                    try:    art = fut.result()
                    except: art = None
                    if art:
                        records.append(art); pb.update(1)
                        if len(records) % SAVE_EVERY == 0:
                            pd.DataFrame(records).to_csv(ckpt, index=False,
                                                          encoding="utf-8")
                            flush_audit()

    if records:
        pd.DataFrame(records).to_csv(ckpt, index=False, encoding="utf-8")
    flush_audit()
    log.info("  [%s] ✔ %d / %d  | %s", name, len(records), cap, BALANCE.status())
    return records

log.info("✅ Per-source scraper ready (4 layers)")


# ╔══════════════════════════════════════════════════════════╗
# ║  CELL 14 — MAIN EXECUTION                               ║
# ║                                                          ║
# ║  Expected runtime: 3–6 hours (CPU-only is fine)         ║
# ║  To resume after interruption: re-run the script.       ║
# ║  Checkpoints are saved every 30 articles per source.    ║
# ╚══════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Albanian fake-news scraper v2")
    parser.add_argument(
        "--data-dir", default=None,
        help="Output directory (default: scraping/data). "
             "Override with SCRAPER_DATA_DIR env var."
    )
    parser.add_argument(
        "--sources", nargs="*", default=None,
        help="Scrape only these source names (default: all)"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Override per-source article cap (e.g. --limit 500)"
    )
    args = parser.parse_args()

    if args.data_dir:
        import scraping.final_scraper as _self
        _self.BASE      = Path(args.data_dir)
        _self.RAW_DIR   = _self.BASE / "raw"
        _self.CKPT_DIR  = _self.BASE / "checkpoints"
        _self.LOG_DIR   = _self.BASE / "logs"
        _self.AUDIT_DIR = _self.BASE / "audit"
        _self.MASTER_CSV  = _self.RAW_DIR  / "articles_raw_v2.csv"
        _self.SEEN_FILE   = _self.CKPT_DIR / "seen_urls_v2.json"
        _self.HASH_FILE   = _self.CKPT_DIR / "seen_hashes_v2.json"
        _self.STATS_FILE  = _self.CKPT_DIR / "label_counts_v2.json"
        _self.AUDIT_FILE  = _self.AUDIT_DIR / "drop_log_v2.csv"
        for _d in [_self.RAW_DIR, _self.CKPT_DIR, _self.LOG_DIR, _self.AUDIT_DIR]:
            _d.mkdir(parents=True, exist_ok=True)
        _self.BALANCE = _self.BalanceController()   # reinitialize with new STATS_FILE

    if args.limit:
        import scraping.final_scraper as _self
        _self.PER_SOURCE_CAP_DEFAULT    = args.limit
        _self.PER_SOURCE_CAP_RELIABLE   = args.limit
        _self.PER_SOURCE_CAP_UNRELIABLE = args.limit
        log.info("  Per-source cap overridden to %d via --limit", args.limit)

    sources_to_run = SOURCES
    if args.sources:
        sources_to_run = [s for s in SOURCES if s["name"] in args.sources]
        if not sources_to_run:
            log.error("No matching sources for: %s", args.sources)
            raise SystemExit(1)

    seen_urls   = load_seen_urls()
    seen_hashes = load_seen_hashes()
    src_stats   = {}

    log.info("="*70)
    log.info("PHASE 1 SCRAPER v2 — %d sources", len(sources_to_run))
    log.info("  Min words: %d  |  Default cap: %d  |  Max pages: %d",
             MIN_WORD_COUNT, PER_SOURCE_CAP_DEFAULT, MAX_PAGES)
    log.info("  Pre-loaded URLs: %d  |  Hashes: %d", len(seen_urls), len(seen_hashes))
    log.info("  Current balance: %s", BALANCE.status())
    log.info("  Output: %s", MASTER_CSV)
    log.info("="*70)

    for idx, source in enumerate(sources_to_run):
        log.info("\n%s", "="*70)
        log.info("SOURCE %d/%d: [%s] %s  (%s)  cap=%d",
                 idx+1, len(sources_to_run), source["country"].upper(),
                 source["name"], source["label_name"],
                 BALANCE.cap_for(source["label"]))
        log.info("%s", "="*70)

        try:
            records = scrape_one_source(source, seen_urls, seen_hashes)
        except KeyboardInterrupt:
            log.warning("Interrupted — saving state...")
            save_seen_urls(seen_urls); save_seen_hashes(seen_hashes); break
        except Exception as e:
            log.error("[%s] Fatal: %s", source["name"], e); records = []

        src_stats[source["name"]] = {
            "count":      len(records),
            "label":      source["label"],
            "label_name": source["label_name"],
            "country":    source["country"],
            "dialect":    source["dialect"],
        }

        new_urls = {r["url"] for r in records}
        seen_urls |= new_urls
        save_seen_urls(seen_urls)
        save_seen_hashes(seen_hashes)
        BALANCE.add(source["label"], len(records))

        if records:
            append_to_master(records)

        time.sleep(random.uniform(4.0, 8.0))   # inter-source polite delay

    # One-time cross-source deduplication now that all sources are done
    total = dedup_master()
    log.info("Master CSV after dedup: %d rows", total)


    # ╔══════════════════════════════════════════════════════════╗
    # ║  CELL 15 — Validation report                            ║
    # ╚══════════════════════════════════════════════════════════╝

    df   = pd.read_csv(MASTER_CSV, encoding="utf-8", low_memory=False)
    SEP  = "═" * 74
    SEP2 = "─" * 74

    print(f"\n{SEP}")
    print(f"{'PHASE 1 VALIDATION REPORT — Albanian Fake News v2':^74}")
    print(f"{SEP}")

    # ── Totals ──────────────────────────────────────────────────────────────
    dupes = len(df) - df["url"].nunique()
    print(f"\n  TOTALS")
    print(f"  Rows            : {len(df):,}")
    print(f"  Unique URLs     : {df['url'].nunique():,}")
    print(f"  Duplicates      : {dupes}  {'WARNING' if dupes>0 else 'OK'}")

    # ── Label + Country distribution ────────────────────────────────────────
    print(f"\n  LABEL x COUNTRY")
    for country in ["albania","kosovo","unknown"]:
        sub = df[df["country"]==country] if "country" in df.columns else df
        if len(sub)==0: continue
        r = (sub["label"]==0).sum(); u = (sub["label"]==1).sum()
        print(f"  {country.upper():<10}: RELIABLE={r:,}  UNRELIABLE={u:,}  "
              f"total={len(sub):,}")

    r_tot = (df["label"]==0).sum(); u_tot = (df["label"]==1).sum()
    ratio = r_tot/max(u_tot,1)
    print(f"\n  TOTAL R:U ratio = {ratio:.2f}  "
          f"{'OK balanced' if ratio<=1.7 else 'WARNING imbalanced'}")

    # ── Dialect distribution ─────────────────────────────────────────────────
    if "dialect" in df.columns:
        print(f"\n  DIALECT DISTRIBUTION")
        for d, cnt in df["dialect"].value_counts().items():
            pct = cnt/len(df)*100
            print(f"  {d:<10}: {cnt:,}  ({pct:.1f}%)")

    # ── Word count ───────────────────────────────────────────────────────────
    print(f"\n  WORD COUNT by label")
    for lbl, lname in [(0,"RELIABLE"),(1,"UNRELIABLE")]:
        s = df[df["label"]==lbl]["word_count"]
        if len(s)==0: continue
        print(f"  {lname:>12}: mean={s.mean():.0f}  median={s.median():.0f}  "
              f"p10={s.quantile(0.10):.0f}  p90={s.quantile(0.90):.0f}  "
              f"max={s.max()}")
    bias = abs(df[df["label"]==0]["word_count"].median() -
               df[df["label"]==1]["word_count"].median()) > 100
    print(f"  {'WARNING Length bias detected — address in Phase 2 truncation.' if bias else 'OK Length distributions similar.'}")

    # ── Per-source results ───────────────────────────────────────────────────
    print(f"\n  SOURCE RESULTS")
    print(f"  {'Source':<30} {'Country':<8} {'Label':>11} {'Articles':>10} {'Dialect':<7} {'Status':>8}")
    print(f"  {SEP2}")

    for name in sorted(src_stats, key=lambda n:(src_stats[n]["label"],
                                                 src_stats[n]["country"],n)):
        d      = src_stats[name]
        cnt    = d["count"]
        status = "FAIL" if cnt==0 else "LOW" if cnt<80 else "OK"
        print(f"  {name:<30} {d['country']:<8} {d['label_name']:>11} "
              f"{cnt:>10,} {d['dialect']:<7} {status:>8}")

    print(f"\n  {'─'*50}")
    for lbl, lname in [(0,"RELIABLE"),(1,"UNRELIABLE")]:
        n = sum(d["count"] for d in src_stats.values() if d["label"]==lbl)
        print(f"  {lname:<28}  {'':>11}  {n:>10,}")
    grand = sum(d["count"] for d in src_stats.values())
    print(f"  {'GRAND TOTAL':<28}  {'':>11}  {grand:>10,}")

    # ── Fetch error summary ──────────────────────────────────────────────────
    if _fetch_errors:
        print(f"\n  TOP FETCH ERRORS (domain x reason)")
        total_by_reason: Dict[str,int] = defaultdict(int)
        for domain_errs in _fetch_errors.values():
            for reason, cnt in domain_errs.items():
                total_by_reason[reason] += cnt
        for reason, cnt in sorted(total_by_reason.items(), key=lambda x:-x[1])[:10]:
            print(f"  {reason:<30}: {cnt:,}")

    # ── Audit log summary ────────────────────────────────────────────────────
    flush_audit()
    if AUDIT_FILE.exists():
        audit_df = pd.read_csv(AUDIT_FILE)
        print(f"\n  DROP AUDIT ({len(audit_df):,} drops total)")
        for reason, cnt in audit_df["reason"].value_counts().head(8).items():
            print(f"  {reason:<35}: {cnt:,}")

    print(f"\n  Raw dataset -> {MASTER_CSV}")
    print(f"\n  Pass {MASTER_CSV} to Phase 2 (cleaning pipeline).")
    print(f"\n{SEP}\n")