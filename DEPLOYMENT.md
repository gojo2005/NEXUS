# NEXUS

NEXUS runs a Streamlit research studio and a FastAPI service. LangGraph coordinates research, hybrid document retrieval, vision, synthesis and cited reports. The backend owns provider credentials, SQLite, local Qdrant and files. Streamlit calls the API from its Python server, including POST event streams and Markdown/PDF downloads. No browser CORS allowance is needed. Keep CORS closed.

**Deployment verdict.** Use Render Free only for a disposable startup and connectivity trial. The full local models exceed a 512 MB budget even for one passage. A healthy API does not establish that a research run will fit. Keep full workloads on a machine with adequate memory and durable storage. No managed database, Redis, container or paid resource is required by this configuration.

## Local measurements

Windows, Python 3.11.18, existing environment, fresh processes, isolated data paths. Values are process working sets in MiB from psutil. These are local measurements, not Render Linux measurements.

| Stage | Working set | Peak |
| --- | ---: | ---: |
| Original FastAPI lifespan startup | 587.2 | 587.2 |
| Optimized FastAPI lifespan startup | 162.2 | 162.2 |
| Single Uvicorn worker after health check | 164.9 | not sampled |
| One BGE query followed by one reranked passage | 897.7 | 1711.2 |

The original route imports pulled Sentence Transformers, PyTorch, pandas and Gemini into memory. Model weights were already loaded on demand. Heavy imports now wait until needed. First loads are serialized per resource. Inference batches default to 8 for embeddings and 2 for reranking. The indexer upserts 64 chunks at a time. The upload handler reuses the spooled file. Empty workspaces avoid embedding inference.

Model weights and native libraries remain resident after first use. BM25 materializes workspace chunks, local Qdrant uses memory, and rendered pages, vision, OCR and parallel agents can add to the peak. OCR and large PDFs were not profiled. The local test used cached models and torch 2.15.0. The Linux CPU wheel below, a clean cloud build, cold model downloads, live provider calls and platform streaming have not been validated here.

## Deploy manually

1. Review the changes and publish them yourself to [gojo2005/NEXUS](https://github.com/gojo2005/NEXUS) on main. Include shared/, frontend/, app/, .streamlit/config.toml and the deployment files. Exclude local data, caches, .env and secrets.toml. Keep the root requirements.txt for the combined development environment and CI.
2. In Render choose **New > Web Service**, connect the repository, select main, leave Root Directory empty, select **Python 3** and **Free**, and turn off automatic deployment. Use one instance. The supplied render.yaml is an alternative Blueprint for the same service. Use one method only.
3. Set the following build command. The CPU wheel avoids installing a GPU runtime. No weights are prefetched.

~~~sh
python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu && python -m pip install --no-cache-dir -r requirements-backend.txt && python -m pip check
~~~

4. Set the start command below and health check path /health. Keep the dollar sign in $PORT. Avoid reload, worker pools and horizontal replicas with local Qdrant.

~~~sh
python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1 --no-access-log
~~~

5. In **Environment**, enter the backend settings below before deploying. Generate a unique random 64-character hex token with a password manager. Store it privately. Use only providers and quotas you have authorized. Never put provider keys in Streamlit.

| Render variable | Value or purpose |
| --- | --- |
| PYTHON_VERSION | 3.11.18 |
| APP_ENV, DEBUG | production and false respectively |
| NEXUS_API_TOKEN | Required access secret, at least 32 printable ASCII characters. Render or production startup fails without it. |
| GROQ_API_KEY | Required for text research and default Groq vision |
| OPENROUTER_API_KEY | Supply for OpenRouter vision fallback. VISION_OPENROUTER_FALLBACK defaults to true. |
| GOOGLE_API_KEY | Supply for Gemini. Set VISION_GEMINI_FALLBACK=true for fallback or VISION_PROVIDER=gemini for primary vision. |
| MAX_CONCURRENT_AGENTS | 2 per research run for the trial. Local default is 4. |
| OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS | Set each to 1 |
| TOKENIZERS_PARALLELISM | false |

Other defaults live in app/config.py. Keep existing model overrides on Render if customized locally. Leave local storage paths at their defaults. The optional EMBEDDING_BATCH_SIZE and RERANK_BATCH_SIZE only control batches. Lower values cannot make the weights fit.

6. Deploy and check the HTTPS service URL followed by /health for healthy status. A request to /workspaces without a token must return 401. Stop if it returns data. Only / and /health are public. API clients use an Authorization header with the Bearer scheme.
7. In [Streamlit Community Cloud](https://share.streamlit.io/) choose **Create app**, select gojo2005/NEXUS, branch main, entrypoint frontend/streamlit_app.py. Under **Advanced settings**, choose Python 3.11. The dependency file beside the entrypoint is frontend/requirements.txt. Confirm the build uses it. In **Secrets**, put only the following top-level setting, replacing the example with the actual Render origin.

~~~toml
NEXUS_API_URL = "https://your-service.onrender.com"
~~~

8. Deploy, restrict viewer access where available, and enter the separate NEXUS access token in the password field when connecting. Never enter a provider key. Confirm Overview and Settings load, then try a disposable workspace and cache statistics. Use **Settings > Disconnect** when done. On an adequately sized backend, test a small PDF, retrieval, a streamed query, both exports and a repeated query for a cache hit.

## Access and operational limits

- This is a single-operator installation. The supplied token authorizes every workspace, history item, deletion, cache action and provider request. Workspace filters separate retrieval results, but provide no user ownership or per-user quotas. Do not distribute the token to untrusted viewers. Rotate it on Render if exposed. Set provider-side spending limits where available. Only use trusted HTTPS endpoints. Tokens are session-local and sent only to the configured API.
- [Render Free](https://render.com/docs/free) sleeps after 15 idle minutes. Wake-up can take about a minute. If a request times out, wait and refresh. Check history before resubmitting. POST requests are never automatically replayed. Proxy timeouts, restarts or memory exhaustion can interrupt streams.
- The free filesystem is ephemeral. Sleep, restarts or redeployment can erase SQLite workspaces, research history, checkpoints and cache, local Qdrant vectors, uploads, extracted images, tables, reports and downloaded weights. Keep originals elsewhere and export reports immediately. Model downloads can recur. Large native dependencies may hit build limits or require Linux libraries unavailable on the host.
- See [Render Python selection](https://render.com/docs/python-version), [web service ports](https://render.com/docs/web-services), [CPU wheels](https://pytorch.org/get-started/previous-versions/), [Streamlit dependency discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) and [Streamlit secrets](https://docs.streamlit.io/develop/concepts/connections/secrets-management).

## Local development

From D:\NEXUS, use two PowerShell terminals with the existing environment. Keep backend credentials in the ignored .env file. Default development mode without a token is for trusted loopback only.

~~~powershell
.\venv\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
~~~

~~~powershell
.\venv\python.exe -m streamlit run frontend/streamlit_app.py
~~~

The frontend defaults to http://127.0.0.1:8000. Set NEXUS_API_URL in its process environment to override it. Set NEXUS_REQUIRE_TOKEN=1 in the frontend process if testing a token-protected loopback backend. Remote connections always require a token and HTTPS.
