import html
import math
import re
from hashlib import sha256
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, time
from typing import Dict, List
from urllib.parse import parse_qs, unquote, urljoin, urlparse
from xml.etree import ElementTree as ET

import requests

from backend.product_config import PRODUCT_NAME
from backend.public_medicine_cache import (
    PublicMedicineCache,
    is_nhs_medicine_page,
    is_official_guidance_page,
)

# Guideline pages change far less often than medicine pages. A stored copy
# is only ever used when the live fetch for this request is late or fails.
GUIDANCE_PAGE_CACHE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60


_DIRECT_GUIDANCE = (
    (
        re.compile(r"\bhypertension\b|\bhigh blood pressure\b", re.IGNORECASE),
        "https://www.nice.org.uk/guidance/ng136/chapter/Recommendations",
        "Hypertension in adults: diagnosis and management",
        "NICE",
        "UK",
        "hypertension adults lifestyle diet exercise alcohol salt treatment stage 1 stage 2 cardiovascular risk antihypertensive medication recommendations",
    ),
    (
        re.compile(
            r"\b(?:acute |lower )?(?:cystitis|urinary tract infection|UTI)\b",
            re.IGNORECASE,
        ),
        "https://www.nice.org.uk/guidance/ng109/chapter/Recommendations",
        "Urinary tract infection (lower): antimicrobial prescribing",
        "NICE",
        "UK",
        "lower urinary tract infection cystitis non-pregnant women antibiotic prescribing nitrofurantoin trimethoprim renal function resistance recommendations",
    ),
    (
        re.compile(r"\bsore throats?\b|\bpharyngitis\b", re.IGNORECASE),
        "https://www.nhs.uk/symptoms/sore-throat/",
        "Sore throat",
        "NHS",
        "UK",
        "sore throat caused viruses bacteria antibiotics difficulty swallow breathing urgent fever dehydration diabetes",
    ),
    (
        re.compile(r"\bmigraines?\b", re.IGNORECASE),
        "https://www.nhs.uk/conditions/migraine/",
        "Migraine",
        "NHS",
        "UK",
        "migraine triggers diary sleep tiredness stress frequency review urgent",
    ),
    (
        re.compile(r"\ban(?:a)?emias?\b", re.IGNORECASE),
        "https://www.who.int/news-room/fact-sheets/detail/anaemia",
        "Anaemia",
        "WHO",
        "International",
        "anaemia causes iron folate pregnancy blood loss inheritance infections vitamin deficiency",
    ),
    (
        re.compile(r"(?=.*\b(?:pregnan\w*|antenatal|maternal)\b)(?=.*\b(?:an(?:a)?emia|iron deficiency)\b)", re.IGNORECASE),
        "https://b-s-h.org.uk/guidelines/guidelines/uk-guidelines-on-the-management-of-iron-deficiency-in-pregnancy",
        "UK guidelines on the management of iron deficiency in pregnancy",
        "British Society for Haematology",
        "UK",
        "pregnancy iron deficiency anaemia ferritin guideline",
    ),
)



_UK_LOCATION = re.compile(
    r"\b(?:uk|u\.k\.|united kingdom|great britain|britain|england|scotland|wales|"
    r"northern ireland)\b",
    re.IGNORECASE,
)
_US_LOCATION = re.compile(
    r"\b(?:us|u\.s\.|usa|u\.s\.a\.|united states(?: of america)?|america)\b",
    re.IGNORECASE,
)


def jurisdiction_for_location(location: str) -> str:
    """Map an explicitly stored location to a guidance jurisdiction.

    Returns "UK", "US" or "" (unknown or ambiguous). Only a country-level
    match counts; nothing is inferred from a city or region alone, so an
    unrecognised location keeps the full multi-jurisdiction search.
    """
    text = (location or "").strip()
    if not text:
        return ""
    is_uk = bool(_UK_LOCATION.search(text))
    is_us = bool(_US_LOCATION.search(text))
    if is_uk == is_us:
        return ""
    return "UK" if is_uk else "US"

class OfficialGuidanceEngine:
    """
    Live retriever for trusted public-health sources.
    Searches official sites in real time so the app can cite current guidance
    rather than relying on hard-coded case-specific responses.
    """

    NICE_SEARCH_URL = "https://www.nice.org.uk/search"
    NHS_SEARCH_URL = "https://www.nhs.uk/search/results"
    MEDLINEPLUS_SEARCH_URL = "https://wsearch.nlm.nih.gov/ws/query"
    CDC_SEARCH_URL = "https://tools.cdc.gov/api/v2/resources/media"
    MYHEALTHFINDER_ITEM_URL = (
        "https://odphp.health.gov/myhealthfinder/api/v4/itemlist.json"
    )
    MYHEALTHFINDER_TOPIC_URL = (
        "https://odphp.health.gov/myhealthfinder/api/v4/topicsearch.json"
    )
    VA_DOD_GUIDELINES_URL = (
        "https://health.mil/About-MHS/MHS-Elements/DVPO/VADOD-CPGs?type=All"
    )
    USER_AGENT = (
        f"{PRODUCT_NAME.replace(' ', '')}/1.0 "
        "(+https://www.nhs.uk/; https://medlineplus.gov/)"
    )

    def __init__(
        self, *, medicine_cache_path: Path | None = None, guidance_cache_path: Path | None = None
    ) -> None:
        self.search_cache: Dict[tuple, List[Dict]] = {}
        self.page_cache: Dict[str, str] = {}
        self.public_medicine_cache = PublicMedicineCache(medicine_cache_path)
        self.guidance_page_cache = PublicMedicineCache(
            guidance_cache_path,
            url_allowed=is_official_guidance_page,
            max_age_seconds=GUIDANCE_PAGE_CACHE_MAX_AGE_SECONDS,
            env_var="PUBLIC_GUIDANCE_CACHE_PATH",
            default_name="public_guidance_cache.sqlite3",
        )
        self.myhealthfinder_topics: List[Dict] | None = None

    def _providers_by_jurisdiction(self) -> Dict[str, tuple]:
        return {
            "UK": (self._search_nice, self._search_nhs),
            "US": (
                self._search_medlineplus,
                self._search_cdc,
                self._search_myhealthfinder,
                self._search_va_dod,
            ),
        }

    def search(
        self,
        queries: str | List[str],
        per_source_limit: int = 1,
        preferred_sources: List[str] | None = None,
        *,
        refresh: bool = False,
        deadline: float | None = None,
        location: str = "",
    ) -> List[Dict]:
        """Search official publishers, local jurisdiction first when known.

        With an explicitly stored location that maps to a jurisdiction, that
        jurisdiction's publishers are queried first and the others only if
        they return nothing (and budget remains). Querying all six at once
        saturated the connection: NICE+NHS alone answered in ~1.5 s but took
        5.7 s alongside the US providers, so the local result missed the
        deadline and the answer was refused. With no known location, every
        publisher is queried in parallel, as before.
        """
        normalized_queries = self._normalize_queries(queries)
        if not normalized_queries:
            return []

        jurisdiction = jurisdiction_for_location(location)
        cache_key = (
            tuple(normalized_queries),
            per_source_limit,
            tuple(sorted(preferred_sources or [])),
            jurisdiction,
        )
        cached = self.search_cache.get(cache_key)
        if cached is not None and not refresh:
            return [dict(source) for source in cached]

        groups = self._providers_by_jurisdiction()
        if jurisdiction:
            stages = [
                groups[jurisdiction],
                tuple(m for key, methods in groups.items() if key != jurisdiction for m in methods),
            ]
        else:
            stages = [tuple(m for methods in groups.values() for m in methods)]

        collected: List[Dict] = []
        all_completed = True
        for stage in stages:
            if deadline is not None and monotonic() >= deadline:
                break
            stage_sources, stage_completed = self._run_providers(
                stage, normalized_queries, per_source_limit, deadline
            )
            collected.extend(stage_sources)
            all_completed = all_completed and stage_completed
            if collected:
                break

        completed_all = all_completed
        preferred_ranked = self._apply_preferred_sources(collected, preferred_sources)
        deduped = self._dedupe_and_number(preferred_ranked)
        enriched = self._enrich_with_page_content(deduped, refresh=refresh, deadline=deadline)
        if enriched and completed_all:
            self.search_cache[cache_key] = [dict(source) for source in enriched]
        return enriched

    def _run_providers(
        self,
        methods: tuple,
        queries: List[str],
        per_source_limit: int,
        deadline: float | None,
    ) -> tuple[List[Dict], bool]:
        """Run provider searches in parallel until done or the deadline.

        Returns (sources, every_provider_finished). A failing provider is
        isolated; a late one is dropped rather than delaying the answer.
        """
        executor = ThreadPoolExecutor(max_workers=min(12, len(queries) * len(methods)))
        try:
            futures = [
                executor.submit(method, query, per_source_limit)
                for query in queries
                for method in methods
            ]
            completed, _ = wait(
                futures,
                timeout=None if deadline is None else max(0, deadline - monotonic()),
            )
            collected: List[Dict] = []
            for future in futures:
                if future not in completed:
                    continue
                try:
                    collected.extend(future.result())
                except Exception as exc:
                    print(f"OfficialGuidanceEngine search fallback: {type(exc).__name__}")
            return collected, len(completed) == len(futures)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def prefetch_direct_guidance(self, question: str, location: str = "") -> list[Future]:
        # Only the fixed publisher URLs leave the process. The question is used
        # locally for routing and source metadata. When the user's location
        # is known, routes for another jurisdiction are skipped (a NICE page
        # is not the right default for someone in the US).
        jurisdiction = jurisdiction_for_location(location)
        jobs = [
            entry[1:]
            for entry in _DIRECT_GUIDANCE
            if entry[0].search(question) and (not jurisdiction or entry[4] == jurisdiction)
        ]
        if not jobs:
            return []
        executor = ThreadPoolExecutor(max_workers=len(jobs))
        try:
            return [executor.submit(self._fetch_direct_guidance, question, *job) for job in jobs]
        finally:
            executor.shutdown(wait=False)

    def _fetch_direct_guidance(
        self, query: str, url: str, title: str, authority: str, jurisdiction: str, focus: str
    ) -> List[Dict]:
        response = requests.get(url, headers={"User-Agent": self.USER_AGENT}, timeout=5)
        response.raise_for_status()
        publisher = urlparse(url)
        final = urlparse(response.url)
        if final.scheme != "https" or final.hostname != publisher.hostname:
            return []
        main = re.search(r"<main\b[^>]*>(.*?)</main>", response.text, re.IGNORECASE | re.DOTALL)
        content = main.group(1) if main else response.text
        # Preserve action headings and their symptom lists together so an excerpt
        # carries both the warning signs and the publisher's matching care route.
        # Guidance recommendations frequently place the clinically decisive
        # drug, dose, threshold, or population in HTML tables rather than
        # prose paragraphs. Keep shorter table cells so those details survive
        # relevance selection instead of returning only the surrounding prose.
        detail = self._publisher_excerpt(content, focus, query)
        if not detail:
            return []
        return [{
            "title": title,
            "journal": authority,
            "section": "Publisher guidance",
            "url": url,
            "query": query,
            "snippet": detail[:400],
            "detail_snippet": detail,
            "provider": authority.lower(),
            "authority": authority,
            "jurisdiction": jurisdiction,
            "source_type": "official_guidance",
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "licence_status": "source_terms",
        }]

    def search_medicine(
        self,
        medicine_name: str,
        limit: int = 4,
        *,
        topic: str = "",
        deadline: float | None = None,
        cached_only: bool = False,
        refresh: bool = False,
    ) -> List[Dict]:
        """Fetch exact NHS medicine pages without relying on the site search UI.

        NHS medicine pages use stable slugs.  This is especially useful when a
        user asks in conversational language or the general NHS search endpoint
        is temporarily unavailable.
        """
        cleaned_name = " ".join((medicine_name or "").split()).strip()
        if not cleaned_name or len(cleaned_name) > 80:
            return []
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 '\-()]+", cleaned_name):
            return []

        slug = re.sub(r"[^a-z0-9]+", "-", cleaned_name.lower()).strip("-")
        if not slug:
            return []

        page_names = [
            f"side-effects-of-{slug}",
            f"about-{slug}",
            f"how-and-when-to-take-{slug}",
            f"common-questions-about-{slug}",
            f"who-can-and-cannot-take-{slug}",
        ][: max(1, min(limit, 4))]
        urls = [
            f"https://www.nhs.uk/medicines/{slug}/{page_name}/"
            for page_name in page_names
        ]
        if cached_only:
            sources = [
                source
                for url in urls
                if (source := self._fetch_exact_nhs_medicine_page(url, cleaned_name, topic, cached_only=True))
            ]
            return self._dedupe_and_number(sources)[:limit]

        executor = ThreadPoolExecutor(max_workers=len(urls))
        try:
            futures = [
                executor.submit(
                    self._fetch_exact_nhs_medicine_page,
                    url,
                    cleaned_name,
                    topic,
                    refresh=refresh,
                )
                for url in urls
            ]
            completed, _ = wait(
                futures, timeout=None if deadline is None else max(0, deadline - monotonic())
            )
            sources = []
            for future in futures:
                if future not in completed:
                    continue
                try:
                    source = future.result()
                except Exception as exc:
                    print(f"OfficialGuidanceEngine medicine-page fallback: {exc}")
                    source = None
                if source:
                    sources.append(source)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        return self._dedupe_and_number(sources)[:limit]

    def _fetch_exact_nhs_medicine_page(
        self, url: str, medicine_name: str, topic: str = "", *, cached_only: bool = False, refresh: bool = False
    ) -> Dict | None:
        page = None if refresh else self.public_medicine_cache.read(url)
        if cached_only and page is None:
            return None
        if page is not None:
            title, paragraphs, fetched_at = page
        else:
            requested_at = time()
            response = requests.get(url, headers={"User-Agent": self.USER_AGENT}, timeout=3)
            same_page = is_nhs_medicine_page(response.url) and response.url.rstrip("/") == url.rstrip("/")
            if response.status_code in {404, 410} and same_page:
                self.public_medicine_cache.discard(url, fetched_before=requested_at)
                return None
            response.raise_for_status()
            if not same_page:
                return None
            fetched_at = time()
            heading = re.search(r"<h1[^>]*>(.*?)</h1>", response.text, re.IGNORECASE | re.DOTALL)
            title = self._clean_html(heading.group(1) if heading else medicine_name)
            main = re.search(r"<main\b[^>]*>(.*?)</main>", response.text, re.IGNORECASE | re.DOTALL)
            paragraphs = self._page_paragraphs(main.group(1) if main else response.text, min_length=30)
            self.public_medicine_cache.write(url, title, paragraphs, fetched_at)

        detail = self._select_relevant_paragraphs(
            paragraphs,
            topic or f"{medicine_name} used treat allergy contraindications side effects",
            max_paragraphs=5,
        )
        if not detail:
            return None
        return {
            "title": title,
            "journal": "NHS",
            "year": "",
            "section": "Medicine guidance",
            "url": url,
            "query": medicine_name,
            "snippet": detail[:500],
            "detail_snippet": detail,
            "provider": "nhs",
            "source_type": "official_guidance",
            "authority": "NHS",
            "retrieved_at": datetime.fromtimestamp(fetched_at, timezone.utc).isoformat(),
            "publisher_snapshot_hash": sha256("\n".join([title, *paragraphs]).encode()).hexdigest(),
            "jurisdiction": "UK",
            "licence_status": "source_terms",
            "licence_url": "https://www.nhs.uk/our-policies/terms-and-conditions/",
        }

    _KEYWORD_STOPWORDS = frozenset(
        """a an the and or of for to in on at by with without is are was were be been being
        do does did have has had what which who whom when where why how should would could
        can may might must shall will my your his her their our its me i we you they she he
        it this that these those there here than then also about into from as if any some
        get go sent send guidance guideline guidelines recommend recommends recommended
        recommendation recommendations according current best evidence based approach
        management manage managing treat treated treating please tell explain need needs
        mean means signs sign help medical advice information patient patients person
        people mother father son daughter wife husband first line first-line choice
        option options""".split()
    )
    # Population words (elderly, child, adults, under 80, pregnant) are kept:
    # dropping "elderly" made "urine infection urgent" return NICE's
    # under-16s UTI guideline for a question about an elderly mother.

    @classmethod
    def _keyword_query(cls, query: str) -> str:
        """Reduce a conversational question to its clinical keywords.

        NICE's site search matches keywords: a full sentence such as "What
        exercise-based management does guidance recommend for non-specific
        low back pain?" returns nothing, while "exercise-based non-specific
        low back pain" returns NG59.
        """
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", query or "")
        kept = [token for token in tokens if token.lower() not in cls._KEYWORD_STOPWORDS]
        return " ".join(kept) or (query or "").strip()

    @staticmethod
    def _nice_recommendations_url(url: str) -> str:
        """Point a NICE guideline result at its Recommendations chapter.

        Search results link the overview page, which has no recommendations,
        so excerpts (and citations) came from a summary. Rewriting the URL
        here costs no extra request; enrichment fetches the right page once.
        """
        if re.fullmatch(r"https://www\.nice\.org\.uk/guidance/(?:ng|cg|ph)\d+/?", url, re.IGNORECASE):
            return f"{url.rstrip('/')}/chapter/Recommendations"
        return url

    def _search_nice(self, query: str, limit: int) -> List[Dict]:
        response = requests.get(
            self.NICE_SEARCH_URL,
            params={"q": self._keyword_query(query)},
            headers={"User-Agent": self.USER_AGENT},
            timeout=6,
        )
        response.raise_for_status()

        html_text = response.text
        pattern = re.compile(
            r'headinglink="(?P<href>/guidance/[^"]+)"[\s\S]*?'
            r'<a href="(?P=href)"><span>(?P<title>.*?)</span></a>[\s\S]*?'
            r'<p class="card__summary"><span>(?P<snippet>.*?)</span></p>',
            re.IGNORECASE,
        )

        matches = []
        for match in pattern.finditer(html_text):
            href = html.unescape(match.group("href"))
            title = self._clean_html(match.group("title"))
            snippet = self._clean_html(match.group("snippet"))
            if not href or not title:
                continue

            matches.append(
                {
                    "title": title,
                    "journal": "NICE",
                    "year": "",
                    "section": "Guidance summary",
                    "url": self._nice_recommendations_url(urljoin("https://www.nice.org.uk", href)),
                    "query": query,
                    "snippet": snippet,
                    "provider": "nice",
                    "source_type": "official_guidance",
                    "authority": "NICE",
                    "jurisdiction": "UK",
                    "licence_status": "source_terms",
                    "licence_url": "https://www.nice.org.uk/reusing-our-content",
                }
            )
            if len(matches) >= limit:
                break

        return matches

    @staticmethod
    def _normalize_queries(queries: str | List[str]) -> List[str]:
        if isinstance(queries, str):
            candidates = [queries]
        else:
            candidates = list(queries)

        normalized = []
        seen = set()
        for query in candidates:
            cleaned = " ".join((query or "").split()).strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            normalized.append(cleaned)
        return normalized[:3]

    def _search_nhs(self, query: str, limit: int) -> List[Dict]:
        response = requests.get(
            self.NHS_SEARCH_URL,
            params={"q": query},
            headers={"User-Agent": self.USER_AGENT},
            timeout=6,
        )
        response.raise_for_status()

        html_text = response.text
        pattern = re.compile(
            r'<a class="app-search-results-item"[^>]*href="(?P<href>[^"]+)"[^>]*>\s*(?P<title>.*?)\s*</a>\s*'
            r'<p class="nhsuk-body-s nhsuk-u-margin-top-2">\s*(?P<snippet>.*?)\s*</p>',
            re.IGNORECASE | re.DOTALL,
        )

        matches = []
        for match in pattern.finditer(html_text):
            href = html.unescape(match.group("href"))
            title = self._clean_html(match.group("title"))
            snippet = self._clean_html(match.group("snippet"))
            target_url = self._resolve_nhs_result_url(href)
            if not target_url or not title:
                continue

            matches.append(
                {
                    "title": title,
                    "journal": "NHS",
                    "year": "",
                    "section": "Search result summary",
                    "url": target_url,
                    "query": query,
                    "snippet": snippet,
                    "provider": "nhs",
                    "source_type": "official_guidance",
                    "authority": "NHS",
                    "jurisdiction": "UK",
                    "licence_status": "source_terms",
                    "licence_url": "https://www.nhs.uk/our-policies/terms-and-conditions/",
                }
            )
            if len(matches) >= limit:
                break

        return matches

    def _search_medlineplus(self, query: str, limit: int) -> List[Dict]:
        response = requests.get(
            self.MEDLINEPLUS_SEARCH_URL,
            params={"db": "healthTopics", "term": query, "retmax": limit},
            headers={"User-Agent": self.USER_AGENT},
            timeout=6,
        )
        response.raise_for_status()

        root = ET.fromstring(response.content)
        documents = []
        for document in root.findall(".//document"):
            title = self._clean_html(self._xml_content(document, "title"))
            snippet = self._clean_html(self._xml_content(document, "snippet"))
            full_summary = self._clean_html(self._xml_content(document, "FullSummary"))
            url = document.attrib.get("url", "")
            if not title or not url:
                continue

            documents.append(
                {
                    "title": title,
                    "journal": "MedlinePlus",
                    "year": "",
                    "section": "Topic summary",
                    "url": url,
                    "query": query,
                    "snippet": snippet or full_summary[:500],
                    "provider": "medlineplus",
                    "source_type": "official_guidance",
                    "authority": "National Library of Medicine",
                    "jurisdiction": "US",
                    "licence_status": "mixed_content_check_notices",
                    "licence_url": "https://medlineplus.gov/about/using/usingcontent/",
                    "attribution": "MedlinePlus, National Library of Medicine",
                }
            )
        return documents[:limit]

    def _search_cdc(self, query: str, limit: int) -> List[Dict]:
        search_terms = [query]
        search_terms.extend(
            token
            for token in sorted(self._search_tokens(query), key=len, reverse=True)
            if token.lower() not in query.lower().split()[:1]
        )
        search_terms = list(dict.fromkeys(search_terms))[:3]

        def search_name(term: str) -> List[Dict]:
            response = requests.get(
                self.CDC_SEARCH_URL,
                params={
                    "name": term,
                    "max": max(1, min(limit * 3, 12)),
                    "mediatypes": "HTML",
                    "languagename": "English",
                },
                headers={"User-Agent": self.USER_AGENT},
                timeout=6,
            )
            response.raise_for_status()
            results = response.json().get("results") or []
            if isinstance(results, dict):
                results = results.get("items") or results.get("results") or []
            return results if isinstance(results, list) else []

        results: List[Dict] = []
        with ThreadPoolExecutor(max_workers=len(search_terms)) as executor:
            for found in executor.map(search_name, search_terms):
                results.extend(found)

        sources: List[Dict] = []
        seen_urls: set[str] = set()
        for item in results:
            source = item.get("source") or {}
            acronym = str(source.get("acronym") or "").upper()
            provider_name = str(source.get("name") or "").lower()
            url = str(
                item.get("targetUrl")
                or item.get("sourceUrl")
                or item.get("persistentUrl")
                or ""
            )
            if (
                acronym != "CDC"
                and "centers for disease control" not in provider_name
                and "cdc.gov" not in url.lower()
            ):
                continue
            title = self._clean_html(
                str(item.get("name") or item.get("title") or "")
            )
            snippet = self._clean_html(
                str(item.get("description") or item.get("featuredText") or "")
            )
            if not title or not url:
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            sources.append(
                {
                    "title": title,
                    "journal": "CDC",
                    "year": self._year_from_date(
                        str(item.get("dateModified") or item.get("datePublished") or "")
                    ),
                    "section": "CDC public health guidance",
                    "url": url,
                    "query": query,
                    "snippet": snippet,
                    "provider": "cdc",
                    "source_type": "official_guidance",
                    "authority": "Centers for Disease Control and Prevention",
                    "jurisdiction": "US",
                    "updated_at": str(
                        item.get("dateModified") or item.get("datePublished") or ""
                    ),
                    "licence_status": "public_domain_us",
                    "licence_url": "https://www.cdc.gov/other/agencymaterials.html",
                    "attribution": "Centers for Disease Control and Prevention",
                }
            )
            if len(sources) >= limit:
                break
        return sources

    def _search_myhealthfinder(self, query: str, limit: int) -> List[Dict]:
        topics = self._myhealthfinder_topic_index()
        query_tokens = self._search_tokens(query)
        ranked = []
        for topic in topics:
            title = str(topic.get("Title") or "")
            title_tokens = self._search_tokens(title)
            score = len(query_tokens & title_tokens)
            if score:
                ranked.append((score, title.lower(), topic))
        ranked.sort(key=lambda item: (-item[0], item[1]))

        sources: List[Dict] = []
        for _score, _title, topic in ranked[: max(1, limit)]:
            topic_id = str(topic.get("Id") or "")
            if not topic_id:
                continue
            response = requests.get(
                self.MYHEALTHFINDER_TOPIC_URL,
                params={"TopicId": topic_id},
                headers={"User-Agent": self.USER_AGENT},
                timeout=6,
            )
            response.raise_for_status()
            resources = (
                response.json()
                .get("Result", {})
                .get("Resources", {})
                .get("Resource", [])
            )
            if isinstance(resources, dict):
                resources = [resources]
            for resource in resources:
                source = self._myhealthfinder_source(resource, query)
                if source:
                    sources.append(source)
                    break
        return sources[:limit]

    def _myhealthfinder_topic_index(self) -> List[Dict]:
        if self.myhealthfinder_topics is not None:
            return [dict(topic) for topic in self.myhealthfinder_topics]
        response = requests.get(
            self.MYHEALTHFINDER_ITEM_URL,
            params={"Type": "topic"},
            headers={"User-Agent": self.USER_AGENT},
            timeout=6,
        )
        response.raise_for_status()
        topics = (
            response.json().get("Result", {}).get("Items", {}).get("Item", [])
        )
        if isinstance(topics, dict):
            topics = [topics]
        self.myhealthfinder_topics = [dict(topic) for topic in topics]
        return [dict(topic) for topic in self.myhealthfinder_topics]

    def _myhealthfinder_source(self, resource: Dict, query: str) -> Dict | None:
        title = self._clean_html(str(resource.get("Title") or ""))
        url = str(resource.get("AccessibleVersion") or "")
        sections = (resource.get("Sections") or {}).get("section", [])
        if isinstance(sections, dict):
            sections = [sections]
        section_text = " ".join(
            self._clean_html(str(section.get("Content") or ""))
            for section in sections[:4]
        ).strip()
        if not title or not url or not section_text:
            return None
        updated_at = self._unix_timestamp_to_iso(str(resource.get("LastUpdate") or ""))
        return {
            "title": title,
            "journal": "MyHealthfinder",
            "year": updated_at[:4] if updated_at else "",
            "section": "Consumer prevention guidance",
            "url": url,
            "query": query,
            "snippet": section_text[:500],
            "detail_snippet": section_text[:1000],
            "provider": "myhealthfinder",
            "source_type": "official_guidance",
            "authority": "Office of Disease Prevention and Health Promotion",
            "jurisdiction": "US",
            "updated_at": updated_at,
            "licence_status": "api_terms",
            "licence_url": (
                "https://odphp.health.gov/our-work/national-health-initiatives/"
                "health-literacy/consumer-health-content/free-web-content/"
                "apis-developers/terms-use"
            ),
            "attribution": "MyHealthfinder, ODPHP",
        }

    def _search_va_dod(self, query: str, limit: int) -> List[Dict]:
        query_tokens = self._search_tokens(query)
        candidates = []
        for href, raw_title in re.findall(
            r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
            self._fetch_va_index_html(),
            flags=re.IGNORECASE | re.DOTALL,
        ):
            url = urljoin(self.VA_DOD_GUIDELINES_URL, html.unescape(href))
            parsed = urlparse(url)
            if parsed.netloc.lower() != "www.healthquality.va.gov":
                continue
            if "/guidelines/" not in parsed.path.lower() or parsed.path.lower().rstrip("/") == "/guidelines":
                continue
            title = self._clean_html(raw_title)
            title_tokens = self._search_tokens(title)
            score = len(query_tokens & title_tokens)
            if not title or not score:
                continue
            candidates.append((score, title.lower(), title, url))
        candidates.sort(key=lambda item: (-item[0], item[1]))

        return [
            {
                "title": title,
                "journal": "VA/DoD",
                "year": "",
                "section": "Clinical practice guideline",
                "url": url,
                "query": query,
                "snippet": f"VA/DoD clinical practice guidance: {title}.",
                "provider": "va/dod",
                "source_type": "official_guidance",
                "authority": "Department of Veterans Affairs and Department of Defense",
                "jurisdiction": "US",
                "licence_status": "federal_source_check_page_notices",
                "licence_url": "https://www.va.gov/web/standards/disclaimer.cfm",
                "attribution": "VA/DoD Clinical Practice Guidelines",
            }
            for _score, _sort_title, title, url in candidates[:limit]
        ]

    def _fetch_va_index_html(self) -> str:
        response = requests.get(
            self.VA_DOD_GUIDELINES_URL,
            headers={"User-Agent": self.USER_AGENT},
            timeout=10,
        )
        response.raise_for_status()
        return response.text

    @staticmethod
    def _dedupe_and_number(sources: List[Dict]) -> List[Dict]:
        unique = []
        seen = set()
        for source in sources:
            key = source.get("url")
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append(source)

        for index, source in enumerate(unique, start=1):
            source["source_id"] = f"S{index}"
        return unique

    @staticmethod
    def _apply_preferred_sources(sources: List[Dict], preferred_sources: List[str] | None) -> List[Dict]:
        if not preferred_sources:
            return sources

        preferred_tokens = {
            token.strip().lower()
            for item in preferred_sources
            for token in (item, item.replace("CKS", "").strip())
            if token.strip()
        }
        if not preferred_tokens:
            return sources

        preferred = []
        non_preferred = []
        for source in sources:
            haystack = " ".join(
                [
                    str(source.get("provider", "")),
                    str(source.get("journal", "")),
                    str(source.get("title", "")),
                ]
            ).lower()
            if any(token in haystack for token in preferred_tokens):
                preferred.append(source)
            else:
                non_preferred.append(source)
        return preferred + non_preferred

    @staticmethod
    def _resolve_nhs_result_url(href: str) -> str:
        parsed = urlparse(href)
        if parsed.path.startswith("/search/click"):
            query_params = parse_qs(parsed.query)
            raw_target = query_params.get("url", [""])[0]
            decoded = unquote(raw_target)
            return urljoin("https://www.nhs.uk", decoded)
        return urljoin("https://www.nhs.uk", href)

    @staticmethod
    def _xml_content(document: ET.Element, name: str) -> str:
        node = document.find(f".//content[@name='{name}']")
        return node.text if node is not None and node.text else ""

    @staticmethod
    def _clean_html(value: str) -> str:
        if not value:
            return ""
        cleaned = re.sub(r"<[^>]+>", " ", value)
        cleaned = html.unescape(cleaned)
        return " ".join(cleaned.split())

    @staticmethod
    def _search_tokens(value: str) -> set[str]:
        stopwords = {
            "about",
            "and",
            "for",
            "from",
            "guidance",
            "health",
            "management",
            "patient",
            "the",
            "with",
        }
        return {
            token
            for token in re.findall(r"[a-z0-9]+", (value or "").lower())
            if len(token) >= 3 and token not in stopwords
        }

    @staticmethod
    def _year_from_date(value: str) -> str:
        match = re.search(r"\b(19|20)\d{2}\b", value or "")
        return match.group(0) if match else ""

    @staticmethod
    def _unix_timestamp_to_iso(value: str) -> str:
        try:
            timestamp = int(value)
        except (TypeError, ValueError):
            return ""
        try:
            return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            return ""

    def _enrich_with_page_content(
        self, sources: List[Dict], *, refresh: bool = False, deadline: float | None = None
    ) -> List[Dict]:
        if not sources:
            return []

        executor = ThreadPoolExecutor(max_workers=min(6, len(sources)))
        try:
            futures = {
                index: executor.submit(self._fetch_page_excerpt, source, refresh=refresh)
                for index, source in enumerate(sources)
                if not source.get("detail_snippet")
            }
            completed, _ = wait(
                futures.values(), timeout=None if deadline is None else max(0, deadline - monotonic())
            )
            enriched = []
            for index, source in enumerate(sources):
                future = futures.get(index)
                if future is None:
                    enriched.append(dict(source))
                    continue
                if future not in completed:
                    # A slow publisher page must not erase an otherwise valid
                    # official search result: use the stored copy of the page
                    # if one is fresh, otherwise the publisher's search summary.
                    enriched.append(self._late_page_fallback(source))
                    continue
                try:
                    enriched.append(future.result())
                except Exception as exc:
                    print(f"OfficialGuidanceEngine page enrichment fallback: {type(exc).__name__}")
                    enriched.append(self._late_page_fallback(source))
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        return enriched

    def _late_page_fallback(self, source: Dict) -> Dict:
        """Evidence for a source whose live page fetch missed the deadline.

        A search summary alone ("This guideline covers ...") cannot support
        any recommendation, which produced "the source does not specify"
        answers for NICE/NHS pages that do specify. Prefer the publisher page
        as last fetched live (within GUIDANCE_PAGE_CACHE_MAX_AGE_SECONDS),
        labelled with its own retrieval time.
        """
        fallback = dict(source)
        cached = self.guidance_page_cache.read(source.get("url", ""))
        if cached:
            _title, units, fetched_at = cached
            query = source.get("query", "")
            excerpt = self._select_relevant_paragraphs(
                units, query, max_paragraphs=8, user_question=query, char_budget=3200
            )
            if excerpt:
                fallback["detail_snippet"] = excerpt
                fallback["retrieved_at"] = datetime.fromtimestamp(fetched_at, timezone.utc).isoformat()
                fallback["content_origin"] = "stored_publisher_page"
                return fallback
        fallback["detail_snippet"] = source.get("snippet", "")
        return fallback

    def _fetch_page_excerpt(self, source: Dict, *, refresh: bool = False) -> Dict:
        enriched = dict(source)
        if source.get("detail_snippet"):
            return enriched
        url = source.get("url", "")
        if not url:
            enriched["detail_snippet"] = source.get("snippet", "")
            return enriched

        cache_key = f"{url}::{source.get('query', '')}"
        cached_excerpt = self.page_cache.get(cache_key)
        if cached_excerpt is not None and not refresh:
            enriched["detail_snippet"] = cached_excerpt
            return enriched

        try:
            response = requests.get(
                url,
                headers={"User-Agent": self.USER_AGENT},
                timeout=6,
            )
            response.raise_for_status()
            main = re.search(r"<main\b[^>]*>(.*?)</main>", response.text, re.IGNORECASE | re.DOTALL)
            units = self._page_paragraphs(main.group(1) if main else response.text, min_length=20)
            if units and response.url.rstrip("/") == url.rstrip("/"):
                self.guidance_page_cache.write(url, source.get("title") or url, units, time())
            query = source.get("query", "")
            paragraph_excerpt = self._select_relevant_paragraphs(
                units, query, max_paragraphs=8, user_question=query, char_budget=3200
            )
            detail_snippet = paragraph_excerpt or source.get("snippet", "")
            enriched["detail_snippet"] = detail_snippet
            self.page_cache[cache_key] = detail_snippet
        except Exception as exc:
            print(f"OfficialGuidanceEngine source fetch failed for {url}: {exc}")
            enriched["detail_snippet"] = source.get("snippet", "")

        return enriched

    def _extract_relevant_paragraphs(self, html_text: str, query: str, max_paragraphs: int = 8) -> str:
        main = re.search(r"<main\b[^>]*>(.*?)</main>", html_text, re.IGNORECASE | re.DOTALL)
        return self._publisher_excerpt(
            main.group(1) if main else html_text, query, query, max_paragraphs=max_paragraphs
        )

    def _publisher_excerpt(
        self, content: str, focus: str, question: str, max_paragraphs: int = 8
    ) -> str:
        """One excerpt path for fixed routes and search results alike.

        Search-result pages previously kept only 3 prose paragraphs of 80+
        characters, which dropped NHS care cards (urgent/999 warning signs),
        NICE recommendation lists and table rows that direct routes kept.
        """
        # Guidance often places the decisive drug, dose, threshold or
        # population in short list items and table cells, so units down to
        # 20 characters are kept; structure keeps them labelled.
        paragraphs = self._page_paragraphs(content, min_length=20)
        return self._select_relevant_paragraphs(
            paragraphs,
            focus,
            max_paragraphs=max_paragraphs,
            user_question=question,
            char_budget=3200,
        )

    def _page_paragraphs(self, html_text: str, min_length: int = 80) -> list[str]:
        """Split a publisher page into self-contained evidence units.

        Units follow the page's own structure rather than raw tags, because a
        clinically decisive detail is often meaningless on its own:
        - a NICE recommendation (``<article class="...recommendation">``) is
          one unit, prefixed with its section heading, including any bullet
          list of criteria ("target organ damage; diabetes; ...");
        - a prose lead-in ending in ":" absorbs the list that follows it;
        - a table row keeps its cells together and is prefixed with the
          table caption, which usually names the population.
        Navigation menus are dropped so they never compete for selection.
        """
        cleaned_html = re.sub(r"<script[\s\S]*?</script>", " ", html_text, flags=re.IGNORECASE)
        cleaned_html = re.sub(r"<style[\s\S]*?</style>", " ", cleaned_html, flags=re.IGNORECASE)
        cleaned_html = re.sub(r"<nav\b[\s\S]*?</nav>", " ", cleaned_html, flags=re.IGNORECASE)
        cleaned_html = re.sub(
            r"<li\b[^>]*class=\"[^\"]*nav[^\"]*\"[^>]*>[\s\S]*?</li>", " ", cleaned_html,
            flags=re.IGNORECASE,
        )

        paragraphs: list[str] = []
        formal_units: list[str] = []  # recommendations + table rows
        heading = ""
        token_re = re.compile(
            r"(?P<heading><h[2-4]\b[^>]*>.*?</h[2-4]>)"
            r"|(?P<article><article\b[^>]*\brecommendation\b[^>]*>.*?</article>)"
            r"|(?P<table><table\b.*?</table>)"
            r"|(?P<list><(?P<lt>ul|ol)\b[^>]*>.*?</(?P=lt)>)"
            r"|(?P<para><(?P<pt>p|li)\b[^>]*>.*?</(?P=pt)>)",
            re.IGNORECASE | re.DOTALL,
        )
        last_was_prose = False
        # A heading ending in ":" introduces the list under it (NHS care
        # cards: "Immediate action required: Call 999 or go to A&E now if:"
        # followed by the warning signs). The signs must never be cited
        # without the care route they belong to.
        heading_lead = ""
        for match in token_re.finditer(cleaned_html):
            if match.group("heading"):
                heading = self._clean_html(match.group("heading"))
                heading_lead = heading if heading.endswith(":") else ""
                last_was_prose = False
            elif match.group("article"):
                body = re.sub(
                    r"<h5\b[^>]*recommendation__number[^>]*>.*?</h5>", " ",
                    match.group("article"), flags=re.IGNORECASE | re.DOTALL,
                )
                body = re.sub(r"</li>", "; </li>", body, flags=re.IGNORECASE)
                text = self._clean_html(body).replace(" ;", ";").rstrip("; ")
                if len(text) >= min(min_length, 20):
                    prefix = heading if heading and not re.fullmatch(r"[\d.]+", heading) else ""
                    unit = f"{prefix}: {text}" if prefix else text
                    paragraphs.append(unit)
                    formal_units.append(unit)
                last_was_prose = False
            elif match.group("table"):
                rows = self._table_rows(match.group("table"), min_length)
                paragraphs.extend(rows)
                formal_units.extend(rows)
                last_was_prose = False
            elif match.group("list"):
                items = [
                    self._clean_html(item)
                    for item in re.findall(
                        r"<li\b[^>]*>(.*?)</li>", match.group("list"), re.IGNORECASE | re.DOTALL
                    )
                ]
                items = [item for item in items if item]
                if last_was_prose and paragraphs and paragraphs[-1].endswith(":") and items:
                    lead = paragraphs.pop()
                    section = heading_lead or heading
                    if section.endswith(":") and not heading_lead:
                        section = ""
                    section = section.rstrip(":")
                    if section and not re.fullmatch(r"[\d.]+", section) and section not in lead:
                        lead = f"{section}: {lead}"
                    paragraphs.append(f"{lead} {'; '.join(items)}")
                elif heading_lead and items:
                    paragraphs.append(f"{heading_lead} {'; '.join(items)}")
                else:
                    paragraphs.extend(item for item in items if len(item) >= min_length)
                heading_lead = ""
                last_was_prose = False
            elif match.group("para"):
                text = self._clean_html(match.group("para"))
                if len(text) >= min_length or (text.endswith(":") and len(text) >= 10):
                    paragraphs.append(text)
                    last_was_prose = True
                    if not text.endswith(":"):
                        heading_lead = ""

        # Guideline pages mix formal recommendations with long committee
        # rationale. Rationale mentions more topic words, so it outscored the
        # recommendations themselves (e.g. no lifestyle recommendation
        # survived for a lifestyle question). When a page has formal
        # recommendations, cite only those and their tables.
        if re.search(r"<article\b[^>]*\brecommendation\b", cleaned_html, re.IGNORECASE):
            return formal_units
        return paragraphs

    def _table_rows(self, table_html: str, min_length: int) -> list[str]:
        # Cells of a row stay together so a drug, its eligibility condition
        # and its dose/duration remain one unit. The caption usually carries
        # the population (e.g. "Table 1 Antibiotics for non-pregnant women
        # aged 16 years and over"); NICE repeats near-identical rows across
        # tables that differ only in population and course length, and a dose
        # detached from its population is unsafe, so every row carries it.
        caption_match = re.search(
            r"<caption\b[^>]*>(.*?)</caption>", table_html, re.IGNORECASE | re.DOTALL
        )
        caption = self._clean_html(caption_match[1]) if caption_match else ""
        rows = []
        for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", table_html, re.IGNORECASE | re.DOTALL):
            if not re.search(r"<td\b", row, re.IGNORECASE):
                continue  # header-only row ("Treatment | Antibiotic...")
            cells = [
                self._clean_html(cell)
                for cell in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.IGNORECASE | re.DOTALL)
            ]
            text = " | ".join(cell for cell in cells if cell)
            if len(text) >= min(min_length, 20):
                rows.append(f"{caption}: {text}" if caption else text)
        return rows

    _QUESTION_STOPWORDS = frozenset(
        "what which when where does should would could have with that this from they them "
        "their your about into help guidance recommend recommends recommended there been "
        "being also than then some more most other over under aged adults adult".split()
    )

    # Lay wording -> publisher wording, so "elderly mother ... signs" can
    # reach "older, frail people ... symptoms". Kept deliberately small.
    _LAY_SYNONYMS = {
        "elderly": "older", "signs": "symptoms", "sign": "symptoms",
        "kids": "children", "baby": "babies", "tummy": "abdominal",
        "urine": "urinary", "pee": "urinary",
    }
    _URGENCY_QUESTION = re.compile(
        r"\b(?:urgent|urgently|emergency|serious|warning|red flags?|999|111|a&e|"
        r"when (?:should|to|do)|worried|danger(?:ous)?)\b",
        re.IGNORECASE,
    )
    _CARE_ROUTE_UNIT = re.compile(
        r"^(?:immediate action required|urgent advice)\s*:", re.IGNORECASE
    )

    @classmethod
    def _select_relevant_paragraphs(
        cls,
        paragraphs: list[str],
        query: str,
        max_paragraphs: int,
        user_question: str = "",
        char_budget: int | None = None,
    ) -> str:
        """Pick the most relevant units, returned in page order.

        ``query`` is the route's topic focus. ``user_question`` terms weigh
        3x so that, within one long guideline, the section the person asked
        about (lifestyle vs drug thresholds) wins. Units built by
        ``_page_paragraphs`` carry their section heading or table caption as
        a "Heading: text" prefix; a question term in that heading adds a
        section bonus so a coherent block of recommendations is kept rather
        than scattered high-keyword sentences. ``char_budget`` bounds the
        excerpt (highest-scoring units first) so downstream claim checking
        sees the same text the answer was generated from.
        """
        query_terms = {term for term in re.findall(r"[a-zA-Z]{4,}", query.lower())}
        question_terms = {
            term
            for term in re.findall(r"[a-zA-Z]{4,}", user_question.lower())
            if term not in cls._QUESTION_STOPWORDS
        }
        question_terms |= {
            cls._LAY_SYNONYMS[term] for term in question_terms if term in cls._LAY_SYNONYMS
        }
        # An urgency question must always see the publisher's care routes
        # (who to call, how fast), not just the symptom descriptions.
        urgency = bool(cls._URGENCY_QUESTION.search(user_question))
        lowered = [paragraph.lower() for paragraph in paragraphs]
        # Rarity weighting: a word on nearly every unit of the page (e.g.
        # "blood pressure" on a hypertension guideline) cannot distinguish
        # sections, while "lifestyle" or "stage" can.
        total = max(len(lowered), 1)
        weight = {
            term: math.log((total + 1) / (1 + sum(1 for lower in lowered if term in lower))) + 0.1
            for term in question_terms
        }
        scored = []
        for index, (paragraph, lower) in enumerate(zip(paragraphs, lowered)):
            score = sum(1 for term in query_terms if term in lower)
            score += 3 * sum(weight[term] for term in question_terms if term in lower)
            heading, sep, _ = lower.partition(": ")
            if sep and len(heading) <= 120:
                score += 5 * sum(weight[term] for term in question_terms if term in heading)
            if urgency and cls._CARE_ROUTE_UNIT.match(paragraph):
                score += 1000
            scored.append((score, index, paragraph))

        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        chosen = []
        used = 0
        for item in scored[:max_paragraphs]:
            if char_budget is not None and chosen and used + len(item[2]) > char_budget:
                continue
            chosen.append(item)
            used += len(item[2]) + 1
        top = sorted(chosen, key=lambda item: item[1])
        return " ".join(item[2] for item in top)
