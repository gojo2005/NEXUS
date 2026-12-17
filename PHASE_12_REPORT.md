# NEXUS Phase 12 stabilization

17 December 2026 · Windows · Python 3.11.18 · D:\NEXUS

## Results at a glance

**122 passed in 73.77 seconds.** The complete suite ran once after the changes using `venv\python.exe -m pytest tests/ -q --tb=short -ra` with a fresh temporary base directory and offline model settings. No failures or skips were reported. The focused stabilization file covers 17 test cases. Live checks are separate from the offline suite.

Work stayed local. No deployment, push, added package, model download or database migration occurred. Application history was opened read-only. The live tests used synthetic content and separate SQLite, checkpoint, image and Qdrant locations. The offline suite used the project's isolated fixtures.

## 1. Research caching

The eight saved runs contained seven partial answers, one completed answer and zero hits. SQLite recorded seven lookups, one write, one invalidation and no remaining entries. Two groups with matching question, mode and workspace contained two and four executions respectively. Each row recorded worker activity. The existing hit branches already returned before entering LangGraph.

Four repeated quick runs had all workers complete. The context budget included ten of fifteen evidence items. The synthesizer marked even the cited run partial, which both execution paths and storage rejected. Three more answers used `【S1】`-style references. The original resolver recognized only `[S1]`, so it found no valid citations in those three answers. A second group included worker failures or partial worker results. Those should be retried.

Both citation forms now resolve against the actual evidence map. Code and math examples are excluded. Unknown identifiers still become unverified. The application keeps the partial status and limitations. A partial result can be reused for up to five minutes only if the context cutoff is the sole limitation, all tasks completed without errors, evidence was used, and mapped citations are present. Worker failures, uncited output, invalid citations, and synthesis fallbacks still miss. No existing record was rewritten or retroactively cached.

The key continues to use trimmed query, mode, workspace, ordered document state and model identity. It now includes the Groq vision model, provider and fallback configuration. Version 2 keys make earlier keys cold. The configurable deep lifetime defaults to 3,600 seconds. Quick uses half, and eligible partial runs use the shorter of the mode TTL and `PARTIAL_CACHE_TTL` (300 seconds by default). Hits do not extend expiration. Force Refresh bypasses lookup and replaces the entry only after a cacheable success. Workspace change checks, expiry, deletion, explicit clearing and invalidation remain in place.

### Live cache measurements

One pair of calls to `POST /research/stream` used the FastAPI in-process test client, live Groq providers, local BGE models and a generated two-box PDF. Both calls used the same workspace and question. Ingestion preceded the timed calls. The miss included first-use reranker startup. Values are individual observations, not a latency distribution or production network measurements.

| Measurement | First request | Repeat |
| --- | ---: | ---: |
| Client wall time to complete SSE response | 19.1833 s | 0.0625 s |
| Backend execution metric | 19.126 s | 0.033 s |
| Planner calls | 1 | 0 |
| Document and multimodal worker calls combined | 2 | 0 |
| Synthesis calls | 1 | 0 |
| Additional vision calls during research | 0 | 0 |

The repeat returned the cited answer with a new run ID, zero executed tasks and only `research_started`, `cache_hit` and `research_completed` events. The Studio badge identifies a hit. Its request timer stops when the frontend stream reader receives the terminal event, excluding Streamlit polling delay. History and previews label persisted backend time separately.

An earlier live trial took 17.5041 s and produced a correct box name but zero mapped citations. It was excluded. The successful pair followed a prompt clarification. Support for the alternate bracket form and later defensive refinements were checked offline. Provider behavior can vary.

## 2. Sidebar Refresh data

The previous callback cleared a session dictionary. Only the current view refetched its own reads, without feedback. Refresh now clears only that session's metadata, loads backend health, workspaces, workspace document lists, cache statistics, recent history and five status counts, then lets the current page reread its filters. Success displays a timestamp with timezone. A failed refresh warns and retains the last successful timestamp. The run queue, selected IDs and widget state remain separate.

A running Streamlit instance against a synthetic API recorded ten GETs for a single workspace, including six history reads. No cache mutation, research submission or LLM call was requested. AppTest also checked that an active run and selections survived. Refresh costs one document-list request per workspace, so large installations may take longer.

## 3. Mathematical rendering

The stored example had four inline expressions and one display expression with TeX delimiters intact. No evidence of double decoding was found in JSON, SSE or SQLite. Streamlit expected dollar delimiters, and the old viewer escaped characters across the whole answer. The shared parser now handles dollar and backslash forms, a narrow set of duplicated TeX commands and known damaged fraction/text escapes within math. It leaves code spans and fences alone. The live view defers unfinished equations. The synthesis prompt requests Markdown with single TeX backslashes.

Chrome rendered eight equations including one display equation and table cells, with zero KaTeX errors in each of the live draft, final Studio answer, Library and report preview. This UI test used synthetic SSE. Separate offline tests passed split equation tokens through the real backend SSE encoder, frontend decoder, SQLite history and report endpoints. Markdown retains portable TeX. The PDF exporter uses readable linear fractions, roots, scripts and symbols. Unsupported TeX falls back to source. A rendered sample PDF was visually inspected with PyMuPDF. Full TeX typesetting and arbitrary malformed input remain outside this implementation.

## 4. Vision and figure analysis

Sparse text previously suppressed both raster and vector analysis. Tables suppressed page rendering. A five-path threshold missed small diagrams. One provider failure stopped the rest of the PDF. Page deduplication could discard a visual result behind text from that page. The visual worker also labeled every result as Gemini.

The parser now considers displayed raster images on sparse pages, inline graphics and substantial drawing paths outside table regions. Page rendering caps the long edge at 4,096 pixels. Repeated assets share one attempt per PDF. Unanalyzed placeholders stay out of the index. The graph retains explicit requests for PDF visuals within the task budget. Retrieval reuses indexed descriptions, including when text ranks higher on that page. An explicit page in a single document remains usable when retrieval fails. The worker records indexed reuse without asserting a provider it cannot establish.

Provider calls are serialized and paced within each process. Defaults allow two retries for selected transient failures, two seconds minimum between starts, ten seconds total wait per image per provider, and 768 output tokens. Long Retry-After values impose a cooldown across images instead of retrying early. Ambiguous read timeouts are not replayed. The optional Gemini fallback uses its own cache. Logs omit raw provider bodies and secrets.

**Live checks.** Groq vision and Gemini each correctly identified the red circle and blue square in a generated image. The PDF test used `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`. It produced one rendered visual and three indexed image chunks. Retrieved image evidence reached synthesis and the cited answer identified the correct target, Cobalt. No extra model download was needed.

**Mocked and local checks.** Simulated 429s verified bounded retries, cooldown, and fallback isolation. Timeout tests covered preservation of native text, repeated assets, and continuation to a different figure. Generated PDFs tested raster images, sparse vector pages and a table beside a diagram. The original 429 headers were unavailable, so the exhausted quota dimension is unknown. A live 429 was not induced. Automatic failover was simulated. The configured fallback remains off unless enabled.

Vision at upload remains opt-in. Existing duplicate uploads are still skipped. Existing documents were not reindexed. The eight-unique-asset ingestion budget, heuristic detection and process-local throttling can still limit coverage. The previous user PDF was unavailable for replay.

## 5. Branding and screenshots

A shared SVG replaces the slanted font glyph, orbit ornament and generic favicon. A violet-to-cyan N connects three nodes. The sidebar, wide header and browser tab use the SVG. Narrow screens retain the sidebar mark. The PDF header uses a high-contrast print variant because MuPDF renders SVG gradient strokes in black.

[Overview and refresh](frontend/screenshots/phase12-overview.png) · [Live draft](frontend/screenshots/phase12-live.png) · [Cached findings](frontend/screenshots/phase12-findings.png) · [SVG](shared/nexus.svg)

Screenshots show synthetic records. Displayed dashboard statistics are illustrative and should not be used as benchmarks.

## Files added or changed

| Area | Paths |
| --- | --- |
| Settings and cache | `.env.example`, `app/config.py`, `app/schemas.py`, `app/services/cache.py`, `app/storage/cache.py`, `app/services/persistent_research.py`, `app/services/streaming_research.py` |
| Agents and routing | `app/agents/synthesizer.py`, `app/prompts/synthesis.py`, `app/graph/nodes.py`, `app/agents/multimodal_agent.py` |
| Vision and ingestion | `app/services/vision.py`, `app/services/llm.py`, `app/services/visual_sources.py`, `app/ingestion/image_processor.py`, `app/ingestion/pdf_parser.py` |
| Formatting and branding | `shared/__init__.py`, `shared/markdown_math.py`, `shared/nexus.svg`, `app/reports/markdown_exporter.py`, `app/reports/pdf_exporter.py`, `app/reports/math_text.py` |
| Frontend | `frontend/components.py`, `frontend/state.py`, `frontend/streamlit_app.py`, `frontend/styles.css`, `frontend/viewer.py`, `frontend/views/knowledge.py`, `frontend/views/overview.py`, `frontend/views/studio.py` |
| Verification | `tests/test_stabilization.py`, the three screenshots linked above, and this report |

The workspace has no Git metadata. The file inventory comes from the edits and local checks. No static type checker was available in this environment.
