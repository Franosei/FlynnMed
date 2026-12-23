from threading import Event
from time import monotonic, time

from backend.official_guidance import OfficialGuidanceEngine


def test_pregnancy_anaemia_prefetch_fetches_only_matching_publisher_pages(monkeypatch):
    calls = []

    def get_page(url, **kwargs):
        calls.append(url)
        response = _MedicinePageResponse(url)
        response.text = (
            "<main><p>Iron deficiency can contribute to anaemia during pregnancy, "
            "and should be evaluated in the appropriate clinical context.</p></main>"
        )
        return response

    monkeypatch.setattr("backend.official_guidance.requests.get", get_page)
    engine = OfficialGuidanceEngine()
    futures = engine.prefetch_direct_guidance("What are the main causes of anemia in pregnancy?")
    sources = [source for future in futures for source in future.result(timeout=2)]

    assert {source["authority"] for source in sources} == {"WHO", "British Society for Haematology"}
    assert len(calls) == 2
    assert all("Iron deficiency" in source["detail_snippet"] for source in sources)
    assert engine.prefetch_direct_guidance("What is a lipid profile?") == []


def test_common_hypertension_and_lower_uti_questions_prefetch_nice(monkeypatch):
    calls = []

    def get_page(url, **kwargs):
        calls.append(url)
        response = _MedicinePageResponse(url)
        response.text = (
            "<main><p>NICE recommendations for adults cover lifestyle, treatment, "
            "renal function, contraindications and appropriate follow-up.</p></main>"
        )
        return response

    monkeypatch.setattr("backend.official_guidance.requests.get", get_page)
    engine = OfficialGuidanceEngine()

    hypertension = engine.prefetch_direct_guidance(
        "Which lifestyle measures help adults with hypertension?"
    )
    assert [source["title"] for future in hypertension for source in future.result()] == [
        "Hypertension in adults: diagnosis and management"
    ]

    cystitis = engine.prefetch_direct_guidance(
        "What is first-line treatment for uncomplicated acute cystitis?"
    )
    assert [source["title"] for future in cystitis for source in future.result()] == [
        "Urinary tract infection (lower): antimicrobial prescribing"
    ]

    assert calls == [
        "https://www.nice.org.uk/guidance/ng136/chapter/Recommendations",
        "https://www.nice.org.uk/guidance/ng109/chapter/Recommendations",
    ]


def test_direct_guidance_preserves_relevant_recommendation_table_cells(monkeypatch):
    def get_page(url, **kwargs):
        response = _MedicinePageResponse(url)
        response.text = """
        <main>
          <p>Use table 1 for non-pregnant women aged 16 years and over.</p>
          <table>
            <tr><th>First choices</th><th>Antibiotic, dose and course</th></tr>
            <tr><td>Nitrofurantoin when eGFR is 45 ml/minute or more</td>
            <td>100 mg modified-release twice daily for 3 days</td></tr>
            <tr><td>Trimethoprim when resistance risk is low</td>
            <td>200 mg twice daily for 3 days</td></tr>
          </table>
        </main>
        """
        return response

    monkeypatch.setattr("backend.official_guidance.requests.get", get_page)
    engine = OfficialGuidanceEngine()
    future, = engine.prefetch_direct_guidance(
        "First-line treatment for uncomplicated acute cystitis"
    )

    source, = future.result()

    assert "Nitrofurantoin" in source["detail_snippet"]
    assert "100 mg modified-release twice daily for 3 days" in source["detail_snippet"]
    assert "Trimethoprim" in source["detail_snippet"]


def test_table_rows_keep_drug_and_keywordless_dose_cell_together():
    engine = OfficialGuidanceEngine()
    distractors = "".join(
        f"<p>Lower urinary tract infection antibiotic prescribing recommendations "
        f"for cystitis, resistance and renal function, point {i}.</p>"
        for i in range(8)
    )
    html_text = (
        f"<main>{distractors}<table>"
        "<tr><td><p>Nitrofurantoin if eGFR 45 ml/minute or more</p></td>"
        "<td><p>100 mg modified-release twice a day for 3 days</p></td></tr>"
        "</table></main>"
    )

    paragraphs = engine._page_paragraphs(html_text, min_length=20)

    assert (
        "Nitrofurantoin if eGFR 45 ml/minute or more | "
        "100 mg modified-release twice a day for 3 days"
    ) in paragraphs
    assert "100 mg modified-release twice a day for 3 days" not in paragraphs


def test_sore_throat_excerpt_preserves_emergency_route_with_short_symptom_list(monkeypatch):
    def get_page(url, **kwargs):
        response = _MedicinePageResponse(url)
        response.text = """
        <main><h2>Immediate action required: Call emergency services now if:</h2>
        <div><ul><li>you cannot swallow</li><li>you are drooling</li></ul></div>
        <h2>Other information</h2><p>Some sore throats improve within a week.</p></main>
        """
        return response

    monkeypatch.setattr("backend.official_guidance.requests.get", get_page)
    future, = OfficialGuidanceEngine().prefetch_direct_guidance("I have a severe sore throat")
    source, = future.result(timeout=2)
    assert (
        "Immediate action required: Call emergency services now if: "
        "you cannot swallow; you are drooling"
    ) in source["detail_snippet"]


class _MedicinePageResponse:
    status_code = 200

    def __init__(self, url: str) -> None:
        self.url = url
        self.text = """
        <html><main>
          <h1>Who can and cannot take flucloxacillin</h1>
          <p>Flucloxacillin is a prescription medicine used for bacterial infections and the exact reason should be confirmed with the prescriber.</p>
          <ul><li>Tell a doctor or pharmacist about a previous allergic reaction to flucloxacillin or another penicillin-type antibiotic before taking it.</li></ul>
        </main></html>
        """

    def raise_for_status(self) -> None:
        return None


def test_exact_medicine_lookup_uses_stable_nhs_pages_and_keeps_allergy_text(
    monkeypatch, tmp_path,
):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _MedicinePageResponse(url)

    monkeypatch.setattr("backend.official_guidance.requests.get", fake_get)

    engine = OfficialGuidanceEngine(medicine_cache_path=tmp_path / "public.sqlite3")
    sources = engine.search_medicine("flucloxacillin", limit=3)

    assert len(sources) == 3
    assert all(source["provider"] == "nhs" for source in sources)
    assert all("/medicines/flucloxacillin/" in source["url"] for source in sources)
    assert any("penicillin-type antibiotic" in source["detail_snippet"] for source in sources)
    assert any("/side-effects-of-flucloxacillin/" in url for url in calls)
    assert engine.search_medicine("flucloxacillin", limit=3) == sources
    assert len(calls) == 3


def test_exact_medicine_lookup_rejects_non_name_input_without_network(monkeypatch):
    monkeypatch.setattr(
        "backend.official_guidance.requests.get",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network called")),
    )

    assert OfficialGuidanceEngine().search_medicine("https://example.com/?x=1") == []


def test_exact_medicine_lookup_returns_completed_pages_before_deadline(monkeypatch, tmp_path):
    release = Event()
    engine = OfficialGuidanceEngine(medicine_cache_path=tmp_path / "public.sqlite3")

    def get_page(url, **kwargs):
        if "/about-" in url:
            release.wait(timeout=3)
        return _MedicinePageResponse(url)

    monkeypatch.setattr("backend.official_guidance.requests.get", get_page)
    try:
        sources = engine.search_medicine("flucloxacillin", limit=2, deadline=monotonic() + 0.5)
        assert len(sources) == 1
        assert "/side-effects-of-flucloxacillin/" in sources[0]["url"]
    finally:
        release.set()


def test_fresh_public_snapshot_is_reused_after_restart_but_expired_copy_is_not(monkeypatch, tmp_path):
    path = tmp_path / "public.sqlite3"
    monkeypatch.setattr("backend.official_guidance.requests.get", lambda url, **kwargs: _MedicinePageResponse(url))
    first = OfficialGuidanceEngine(medicine_cache_path=path).search_medicine("flucloxacillin", limit=1)[0]
    monkeypatch.setattr(
        "backend.official_guidance.requests.get",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network called")),
    )

    restarted = OfficialGuidanceEngine(medicine_cache_path=path)
    cached = restarted.search_medicine("flucloxacillin", limit=1, topic="allergy", cached_only=True)[0]
    assert cached["url"] == first["url"]
    assert cached["retrieved_at"] == first["retrieved_at"]
    assert cached["publisher_snapshot_hash"] == first["publisher_snapshot_hash"]

    monkeypatch.setattr("backend.public_medicine_cache.time", lambda: time() + 86401)
    assert restarted.search_medicine("flucloxacillin", limit=1, cached_only=True) == []


def test_medicine_redirect_is_not_eligible_for_cache(monkeypatch, tmp_path):
    path = tmp_path / "public.sqlite3"
    monkeypatch.setattr(
        "backend.official_guidance.requests.get",
        lambda url, **kwargs: _MedicinePageResponse("https://example.com/"),
    )
    engine = OfficialGuidanceEngine(medicine_cache_path=path)
    assert engine.search_medicine("flucloxacillin") == []
    assert not path.exists()


def test_live_withdrawal_removes_the_cached_page(monkeypatch, tmp_path):
    engine = OfficialGuidanceEngine(medicine_cache_path=tmp_path / "public.sqlite3")
    monkeypatch.setattr("backend.official_guidance.requests.get", lambda url, **kwargs: _MedicinePageResponse(url))
    assert engine.search_medicine("flucloxacillin", limit=1)

    def gone(url, **kwargs):
        response = _MedicinePageResponse(url)
        response.status_code = 410
        return response

    monkeypatch.setattr("backend.official_guidance.requests.get", gone)
    assert engine.search_medicine("flucloxacillin", limit=1, refresh=True) == []
    assert engine.search_medicine("flucloxacillin", limit=1, cached_only=True) == []


class _JsonResponse:
    status_code = 200

    def __init__(self, payload=None, text=""):
        self._payload = payload or {}
        self.text = text
        self.content = text.encode("utf-8")

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_cdc_search_returns_only_cdc_content_with_provenance(monkeypatch):
    payload = {
        "results": [
            {
                "name": "About seasonal influenza",
                "description": "CDC information about influenza symptoms and prevention.",
                "targetUrl": "https://www.cdc.gov/flu/about/index.html",
                "source": {"name": "Centers for Disease Control and Prevention", "acronym": "CDC"},
                "dateModified": "2026-01-15T00:00:00Z",
            },
            {
                "name": "Unrelated third-party item",
                "description": "Not a CDC source.",
                "targetUrl": "https://example.com/flu",
                "source": {"name": "Example", "acronym": "EX"},
            },
        ]
    }
    monkeypatch.setattr(
        "backend.official_guidance.requests.get",
        lambda *args, **kwargs: _JsonResponse(payload),
    )

    sources = OfficialGuidanceEngine()._search_cdc("seasonal influenza", 2)

    assert len(sources) == 1
    assert sources[0]["provider"] == "cdc"
    assert sources[0]["jurisdiction"] == "US"
    assert sources[0]["licence_status"] == "public_domain_us"
    assert sources[0]["updated_at"] == "2026-01-15T00:00:00Z"


def test_myhealthfinder_search_ranks_topics_and_preserves_attribution(monkeypatch):
    item_list = {
        "Result": {
            "Items": {
                "Item": [
                    {"Id": "10", "Title": "Eat Healthy"},
                    {"Id": "20", "Title": "Get Screened for Colorectal Cancer"},
                ]
            }
        }
    }
    topic = {
        "Result": {
            "Resources": {
                "Resource": [
                    {
                        "Id": "20",
                        "Title": "Get Screened for Colorectal Cancer",
                        "LastUpdate": "1745432126",
                        "AccessibleVersion": "https://odphp.health.gov/myhealthfinder/colorectal-screening",
                        "Sections": {
                            "section": [
                                {
                                    "Title": "The Basics",
                                    "Content": "<p>Screening can help find colorectal cancer early.</p>",
                                }
                            ]
                        },
                    }
                ]
            }
        }
    }

    def fake_get(url, **kwargs):
        if "itemlist" in url:
            return _JsonResponse(item_list)
        assert kwargs["params"]["TopicId"] == "20"
        return _JsonResponse(topic)

    monkeypatch.setattr("backend.official_guidance.requests.get", fake_get)

    sources = OfficialGuidanceEngine()._search_myhealthfinder(
        "colorectal cancer screening", 1
    )

    assert len(sources) == 1
    assert sources[0]["provider"] == "myhealthfinder"
    assert sources[0]["jurisdiction"] == "US"
    assert sources[0]["attribution"] == "MyHealthfinder, ODPHP"
    assert "find colorectal cancer early" in sources[0]["detail_snippet"]


def test_va_dod_search_uses_only_guideline_links(monkeypatch):
    html = """
    <a href="https://www.healthquality.va.gov/guidelines/CD/asthma/">The Primary Care Management of Asthma</a>
    <a href="/about/index.asp">About the VA</a>
    """
    engine = OfficialGuidanceEngine()
    monkeypatch.setattr(engine, "_fetch_va_index_html", lambda: html)

    sources = engine._search_va_dod("asthma management", 2)

    assert len(sources) == 1
    assert sources[0]["provider"] == "va/dod"
    assert sources[0]["jurisdiction"] == "US"
    assert sources[0]["url"].startswith("https://www.healthquality.va.gov/guidelines/")


def test_search_runs_all_official_providers_and_isolates_failure(monkeypatch):
    engine = OfficialGuidanceEngine()
    monkeypatch.setattr(engine, "_search_nice", lambda *args: [{"url": "https://nice/1"}])
    monkeypatch.setattr(engine, "_search_nhs", lambda *args: [{"url": "https://nhs/1"}])
    monkeypatch.setattr(
        engine,
        "_search_medlineplus",
        lambda *args: [{"url": "https://medlineplus/1"}],
    )
    monkeypatch.setattr(engine, "_search_cdc", lambda *args: [{"url": "https://cdc/1"}])
    monkeypatch.setattr(
        engine,
        "_search_myhealthfinder",
        lambda *args: (_ for _ in ()).throw(RuntimeError("temporary failure")),
    )
    monkeypatch.setattr(
        engine,
        "_search_va_dod",
        lambda *args: [{"url": "https://va/1"}],
    )
    monkeypatch.setattr(engine, "_enrich_with_page_content", lambda sources, **kwargs: sources)

    sources = engine.search("asthma", per_source_limit=1)

    assert {source["url"] for source in sources} == {
        "https://nice/1",
        "https://nhs/1",
        "https://medlineplus/1",
        "https://cdc/1",
        "https://va/1",
    }
    assert [source["source_id"] for source in sources] == [
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
    ]


def test_slow_page_enrichment_keeps_official_search_summary(monkeypatch):
    release = Event()
    engine = OfficialGuidanceEngine()
    source = {
        "title": "Hypertension in adults",
        "url": "https://www.nice.org.uk/guidance/ng136",
        "snippet": "Recommendations on diagnosing and managing hypertension in adults.",
        "authority": "NICE",
        "source_type": "official_guidance",
    }

    def slow_enrichment(item, **kwargs):
        release.wait(timeout=2)
        return {**item, "detail_snippet": "Late full-page excerpt"}

    monkeypatch.setattr(engine, "_fetch_page_excerpt", slow_enrichment)
    try:
        enriched = engine._enrich_with_page_content(
            [source], deadline=monotonic() + 0.05
        )
    finally:
        release.set()

    assert len(enriched) == 1
    assert enriched[0]["authority"] == "NICE"
    assert enriched[0]["detail_snippet"] == source["snippet"]


def test_failed_page_enrichment_keeps_official_search_summary(monkeypatch):
    engine = OfficialGuidanceEngine()
    source = {
        "title": "Lower UTI antimicrobial prescribing",
        "url": "https://www.nice.org.uk/guidance/ng109",
        "snippet": "Antimicrobial prescribing recommendations for lower urinary tract infection.",
        "authority": "NICE",
        "source_type": "official_guidance",
    }
    monkeypatch.setattr(
        engine,
        "_fetch_page_excerpt",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("publisher timeout")),
    )

    enriched = engine._enrich_with_page_content([source])

    assert len(enriched) == 1
    assert enriched[0]["detail_snippet"] == source["snippet"]


def _record_providers(monkeypatch, engine, results):
    calls = []

    def provider(name):
        def run(query, limit):
            calls.append(name)
            return results.get(name, [])
        return run

    for name in ("nice", "nhs", "medlineplus", "cdc", "myhealthfinder", "va_dod"):
        monkeypatch.setattr(engine, f"_search_{name}", provider(name))
    monkeypatch.setattr(engine, "_enrich_with_page_content", lambda sources, **kwargs: sources)
    return calls


def test_uk_location_queries_uk_publishers_only_when_they_answer(monkeypatch):
    engine = OfficialGuidanceEngine()
    calls = _record_providers(
        monkeypatch, engine, {"nhs": [{"url": "https://nhs/uti"}], "cdc": [{"url": "https://cdc/uti"}]}
    )

    sources = engine.search("urine infection", location="Leeds, England")

    assert sorted(calls) == ["nhs", "nice"]
    assert [source["url"] for source in sources] == ["https://nhs/uti"]


def test_local_jurisdiction_falls_back_to_other_publishers_when_empty(monkeypatch):
    engine = OfficialGuidanceEngine()
    calls = _record_providers(monkeypatch, engine, {"nice": [{"url": "https://nice/x"}]})

    sources = engine.search("rare topic", location="United States")

    assert set(calls[:4]) == {"medlineplus", "cdc", "myhealthfinder", "va_dod"}
    assert set(calls[4:]) == {"nice", "nhs"}
    assert [source["url"] for source in sources] == ["https://nice/x"]


def test_unknown_location_keeps_full_parallel_search(monkeypatch):
    engine = OfficialGuidanceEngine()
    calls = _record_providers(monkeypatch, engine, {"nhs": [{"url": "https://nhs/1"}]})

    engine.search("asthma", location="Lagos")

    assert sorted(calls) == ["cdc", "medlineplus", "myhealthfinder", "nhs", "nice", "va_dod"]


def test_jurisdiction_for_location_requires_an_explicit_country():
    from backend.official_guidance import jurisdiction_for_location

    assert jurisdiction_for_location("Cardiff, Wales") == "UK"
    assert jurisdiction_for_location("United Kingdom") == "UK"
    assert jurisdiction_for_location("Austin, USA") == "US"
    assert jurisdiction_for_location("Manchester") == ""
    assert jurisdiction_for_location("") == ""
    assert jurisdiction_for_location("UK / USA") == ""


def test_direct_uk_routes_are_skipped_for_a_known_us_location(monkeypatch):
    monkeypatch.setattr(
        "backend.official_guidance.requests.get",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no UK page fetch expected")),
    )
    engine = OfficialGuidanceEngine()

    assert engine.prefetch_direct_guidance("hypertension lifestyle", location="USA") == []


def test_nice_search_sends_clinical_keywords_not_the_full_sentence(monkeypatch):
    sent = {}

    def get(url, params=None, **kwargs):
        sent["q"] = params["q"]
        return _MedicinePageResponse(url)

    monkeypatch.setattr("backend.official_guidance.requests.get", get)
    OfficialGuidanceEngine()._search_nice(
        "What exercise-based management does guidance recommend for non-specific low back pain?", 1
    )

    assert sent["q"] == "exercise-based non-specific low back pain"


def test_urgency_question_keeps_labelled_nhs_care_routes():
    engine = OfficialGuidanceEngine()
    html_text = """
    <main>
      <h2>Symptoms of a UTI</h2><p>Symptoms may include:</p><ul><li>pain when peeing</li></ul>
      <h3>Symptoms in older, frail people</h3>
      <p>In older, frail people, symptoms of a UTI may also include:</p>
      <ul><li>changes in behaviour, such as acting confused</li></ul>
      <h2>Urgent advice: Ask for an urgent GP appointment or get help from NHS 111 if:</h2>
      <p>You think someone you care for may have a UTI and:</p>
      <ul><li>you're aged 65 or older</li><li>you have diabetes</li></ul>
      <h2>Immediate action required: Call 999 or go to A&amp;E now if:</h2>
      <ul><li>you are confused, drowsy, or have difficulty speaking</li></ul>
      <h2>Causes</h2><p>UTIs are usually caused by bacteria entering the urinary tract area.</p>
    </main>
    """

    excerpt = engine._extract_relevant_paragraphs(
        html_text, "My elderly mother may have a urine infection. What signs need urgent help?"
    )

    assert (
        "Urgent advice: Ask for an urgent GP appointment or get help from NHS 111 if: "
        "You think someone you care for may have a UTI and: you're aged 65 or older; you have diabetes"
    ) in excerpt
    assert (
        "Immediate action required: Call 999 or go to A&E now if: "
        "you are confused, drowsy, or have difficulty speaking"
    ) in excerpt
    assert "Symptoms in older, frail people: In older, frail people" in excerpt


def test_nice_guideline_results_point_at_recommendations_chapter():
    rewrite = OfficialGuidanceEngine._nice_recommendations_url

    assert (
        rewrite("https://www.nice.org.uk/guidance/ng59")
        == "https://www.nice.org.uk/guidance/ng59/chapter/Recommendations"
    )
    assert rewrite("https://www.nice.org.uk/guidance/qs155") == "https://www.nice.org.uk/guidance/qs155"
    assert (
        rewrite("https://www.nice.org.uk/guidance/ng136/chapter/Recommendations")
        == "https://www.nice.org.uk/guidance/ng136/chapter/Recommendations"
    )


def test_late_page_fetch_uses_stored_publisher_page_not_search_summary(monkeypatch):
    url = "https://www.nice.org.uk/guidance/ng59/chapter/Recommendations"

    def live_page(requested, **kwargs):
        response = _MedicinePageResponse(requested)
        response.text = (
            "<main><h4>Non-pharmacological interventions</h4>"
            "<article class='numbered-paragraph recommendation'><div><p>Consider a group "
            "exercise programme for people with a flare-up of low back pain.</p></div></article></main>"
        )
        return response

    monkeypatch.setattr("backend.official_guidance.requests.get", live_page)
    engine = OfficialGuidanceEngine()
    source = {
        "title": "Low back pain and sciatica in over 16s",
        "url": url,
        "query": "exercise for low back pain",
        "snippet": "This guideline covers assessing and managing low back pain.",
        "authority": "NICE",
    }
    engine._fetch_page_excerpt(source)  # an earlier request fetched it live

    release = Event()

    def slow(*args, **kwargs):
        release.wait(timeout=2)
        raise RuntimeError("too late")

    monkeypatch.setattr(engine, "_fetch_page_excerpt", slow)
    try:
        enriched, = engine._enrich_with_page_content([source], deadline=monotonic() + 0.05)
    finally:
        release.set()

    assert "group exercise programme" in enriched["detail_snippet"]
    assert enriched["content_origin"] == "stored_publisher_page"
    assert enriched["retrieved_at"]
