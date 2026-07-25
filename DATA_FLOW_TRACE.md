# Data Flow Trace — VERIFIED against actual source

> How to use this doc: every code block starts with a **📍 File + line** header.
> Open that file, jump to the line, and confirm the code matches. If anything
> here ever drifts from the real file, the real file wins.
>
> Question traced: user types **"What is caching?"** and presses Enter.

Verified on: (regenerate anytime by re-reading the files listed below)

Files involved and their roles:
| File | Role |
|------|------|
| `app/static/index.html` | Browser UI + fetch + SSE reader |
| `app/api/schemas.py` | Request/response validation (Pydantic) |
| `app/api/routes.py` | `/chat/stream` endpoint |
| `app/api/dependencies.py` | `Depends(get_chain)` wiring |
| `app/rag/chain.py` | `RAGChain.stream_answer()` orchestrator |
| `app/rag/history.py` | `ChatHistoryManager` (session + memory) |
| `app/services/vectorstore_service.py` | `VectorStoreService.search()` facade |
| `app/rag/retriever.py` | `DocumentRetriever.retrieve()` + strategies |
| `app/rag/prompts.py` | `QA_PROMPT` template |
| `app/rag/llm.py` | `get_llm()` model factory |

---

# STEP 1 — Browser: the input box

### 📍 `app/static/index.html` — lines 602–607 (the textarea)
```html
    <div class="input-row">
      <textarea id="questionInput" placeholder="Ask a question about your documents..." rows="1"
                onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMessage()}"></textarea>
      <button class="send-btn" id="sendBtn" onclick="sendMessage()">➜</button>
    </div>
```
**What to notice:** there is NO `addEventListener("keypress", ...)`. The trigger is an
inline `onkeydown` attribute right on the `<textarea>`. Pressing Enter (without Shift)
calls `sendMessage()`. The send button's `onclick` also calls `sendMessage()`.

### 📍 `app/static/index.html` — lines 614–616 (module-level globals)
```javascript
const API = '/api/v1';
let sessionId = null;
let isStreaming = false;
```
**What to notice:** `sessionId` is a plain JavaScript variable in memory — **not**
`localStorage`. It starts as `null` and is filled in later from the server's response.

---

# STEP 2 — Browser: `sendMessage()` reads input and guards

### 📍 `app/static/index.html` — lines 776–793
```javascript
async function sendMessage() {
  const input = document.getElementById('questionInput');
  const question = input.value.trim();
  if (!question || isStreaming) return;

  // Remove welcome screen
  const welcome = document.getElementById('welcome');
  if (welcome) welcome.remove();

  // Show user message
  appendMessage('user', question);
  input.value = '';
  autoResize(input);

  // Show typing indicator
  const typingId = appendTyping();

  isStreaming = true;
  document.getElementById('sendBtn').disabled = true;
```
**Line by line:**
- `input.value.trim()` → `"What is caching?"` (whitespace stripped).
- `if (!question || isStreaming) return;` → ignores empty input, and ignores a new
  send while a previous answer is still streaming.
- `appendMessage('user', question)` → paints your grey user bubble immediately.
- `appendTyping()` → shows the "…" typing indicator while we wait.
- `isStreaming = true` + `sendBtn.disabled = true` → lock the UI during streaming.

---

# STEP 3 — Browser: build the request body

### 📍 `app/static/index.html` — lines 796–806
```javascript
  try {
    const body = { question };
    if (sessionId) body.session_id = sessionId;
    if (selectedDocId) body.document_id = selectedDocId;

    const res = await fetch(`${API}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
```
**What to notice (this is different from the old draft):**
- The body starts as just `{ question }`.
- `session_id` is added **only if** `sessionId` is truthy. On the first question it's
  `null`, so the key is **omitted entirely** (not sent as `null`).
- `document_id` is added only if you clicked a document in the sidebar
  (`selectedDocId`). Otherwise omitted.
- URL is `` `${API}/chat/stream` `` = `/api/v1/chat/stream`.

**Actual JSON sent on first question:**
```json
{ "question": "What is caching?" }
```
That's it — no nulls.

---

# STEP 4 — Server: request validation (Pydantic)

### 📍 `app/api/schemas.py` — lines 37–71 (`ChatRequest`)
```python
class ChatRequest(BaseModel):
    """Request body for the /chat endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's question about the indexed documents.",
        examples=["What are the key findings in chapter 3?"],
    )
    session_id: Optional[str] = Field(default=None, ...)
    document_id: Optional[str] = Field(default=None, ...)
    top_k: Optional[int] = Field(default=None, ge=1, le=50, ...)
    strategy: Optional[str] = Field(default=None, ...)
    filters: Optional[MetadataFilter] = Field(default=None, ...)
```
**What to notice:** `question` is required (`...`) and must be 1–2000 chars. Every
other field defaults to `None`. Because the browser omitted them, they all become
`None` on the Python side.

---

# STEP 5 — Server: the `/chat/stream` endpoint

### 📍 `app/api/routes.py` — lines 251–271
```python
async def chat_stream(
    request: ChatRequest,
    rag_chain: RAGChain = Depends(get_chain),
):
    """Stream a RAG answer via Server-Sent Events."""

    async def event_generator():
        async for chunk in rag_chain.stream_answer(
            question=request.question,
            session_id=request.session_id,
            document_id=request.document_id,
        ):
            yield f"data: {chunk}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        ...
    )
```
**What to notice (corrected):**
- `rag_chain` is supplied by `Depends(get_chain)` — dependency injection, not a direct
  `get_rag_chain()` call inside the function.
- Only three things are passed to `stream_answer`: `question`, `session_id`,
  `document_id`. Note `top_k`, `strategy`, `filters` are **not** forwarded on the
  streaming path (they're only used by the non-streaming `/chat` route).
- Each `chunk` returned by `stream_answer` is already a JSON string; the endpoint just
  wraps it as `data: <chunk>\n\n` (SSE framing).

### 📍 `app/api/dependencies.py` — lines 28–30 (`get_chain`)
```python
def get_chain() -> RAGChain:
    """Return the RAGChain singleton."""
    return get_rag_chain()
```

---

# STEP 6 — Server: `RAGChain.stream_answer()` orchestration

This one method runs the whole pipeline. Real file: `app/rag/chain.py`.

### 📍 `app/rag/chain.py` — lines 217–244 (signature + session)
```python
    async def stream_answer(
        self,
        question: str,
        session_id: str | None = None,
        document_id: str | None = None,
    ) -> AsyncIterator[str]:
        ...
        import json

        settings = get_settings()

        # Manage session
        session_id = self._history.get_or_create_session(session_id)
        chat_history = self._history.get_history(session_id)
```
- Line 243: `get_or_create_session(None)` → creates a new session, returns a UUID.
- Line 244: `get_history(session_id)` → `[]` on the first turn.

### 📍 `app/rag/chain.py` — lines 247–255 (contextualize + retrieve)
```python
        # Contextualize
        contextualized_query = await self._contextualize_question(
            question, chat_history
        )

        # Retrieve
        results = self._vs_service.search(
            query=contextualized_query,
            document_id=document_id,
        )
```
- Line 247: rewrite the question if there's history (there isn't yet → returned as-is).
- Line 252: retrieve chunks. Note only `query` and `document_id` are passed here — so
  `top_k`/`strategy` fall back to config defaults downstream.

### 📍 `app/rag/chain.py` — lines 257–274 (rerank + format + emit sources)
```python
        # Rerank if enabled
        if self._reranker and results:
            results = self._reranker.rerank(
                query=contextualized_query,
                documents=results,
                top_k=self._settings.rerank_top_k,
            )

        context_str, sources = self._format_context(results)

        # Emit sources first
        yield json.dumps({
            "type": "sources",
            "session_id": session_id,
            "sources": [s.model_dump() for s in sources],
        })
```
- Reranking is skipped unless `ENABLE_RERANKING=true`.
- Line 265: build the context string + `SourceChunk` list.
- Line 268: **first SSE event** — the `sources` event. This is what fills the page
  tags in the UI.

### 📍 `app/rag/chain.py` — lines 276–296 (prompt + token stream)
```python
        # Stream answer tokens
        full_answer_parts: list[str] = []
        prompt_messages = await QA_PROMPT.ainvoke({
            "context": context_str,
            "chat_history": chat_history,
            "input": question,
        })

        try:
            async for chunk in self._llm.astream(prompt_messages):
                token = chunk.content
                if token:
                    full_answer_parts.append(token)
                    yield json.dumps({
                        "type": "token",
                        "content": token,
                    })
        except Exception as e:
            yield json.dumps({
                "type": "error",
                "detail": str(e),
            })
            return
```
- Line 276: fill the prompt template with context + (empty) history + question.
- Line 283: `self._llm.astream(...)` streams tokens from OpenAI.
- Line 287: each non-empty token becomes a `token` SSE event.

### 📍 `app/rag/chain.py` — lines 299–306 (save history + done)
```python
        # Record in history
        full_answer = "".join(full_answer_parts)
        self._history.add_exchange(session_id, question, full_answer)

        # Final completion signal
        yield json.dumps({
            "type": "done",
            "session_id": session_id,
        })
```
- Line 300: join all tokens into the full answer and store the turn.
- Line 303: **final SSE event** — `done`, carrying the `session_id` back so the browser
  can send it with the next question.

---

# STEP 7 — Inside the pieces `stream_answer` calls

## 7a. Session + memory — `app/rag/history.py`

### 📍 `app/rag/history.py` — lines 59–75 (`get_or_create_session`, `get_history`)
```python
    def get_or_create_session(self, session_id: str | None) -> str:
        if session_id and session_id in self._histories:
            return session_id
        return self.create_session()

    def get_history(self, session_id: str) -> list[BaseMessage]:
        return list(self._histories.get(session_id, []))
```

### 📍 `app/rag/history.py` — lines 77–107 (`add_exchange` — note the param names)
```python
    def add_exchange(
        self,
        session_id: str,
        question: str,
        answer: str,
    ) -> None:
        ...
        with self._locks[session_id]:
            history = self._histories[session_id]
            history.append(HumanMessage(content=question))
            history.append(AIMessage(content=answer))

            # Prune: keep only the last N turns (each turn = 2 messages)
            max_messages = self.max_turns * 2
            if len(history) > max_messages:
                pruned_count = len(history) - max_messages
                self._histories[session_id] = history[-max_messages:]
```
**Corrected details:** the parameters are `question` and `answer` (not
`user_message`/`assistant_message`). Storage is `self._histories` (a `defaultdict`),
locks are `self._locks`. Pruning keeps the last `max_turns * 2` messages.

## 7b. Retrieval facade — `app/services/vectorstore_service.py`

### 📍 `app/services/vectorstore_service.py` — lines 78–111 (`search`)
```python
    def search(
        self,
        query: str,
        top_k: int | None = None,
        document_id: str | None = None,
        strategy: RetrievalStrategy | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
        source_filename: str | None = None,
    ) -> list[tuple[Document, float]]:
        ...
        return self._retriever.retrieve(
            query=query,
            top_k=top_k,
            document_id=document_id,
            strategy=strategy,
            page_start=page_start,
            page_end=page_end,
            source_filename=source_filename,
        )
```
**Corrected detail:** this facade does **no** default-filling. It passes everything
straight through to `DocumentRetriever.retrieve()`. (The old draft wrongly showed
`top_k = top_k or self._settings.top_k` happening here.)

## 7c. Retrieval logic — `app/rag/retriever.py`

### 📍 `app/rag/retriever.py` — lines 74–96 (defaults + strategy switch)
```python
        top_k = top_k or self._settings.top_k
        strategy = strategy or self._settings.retrieval_strategy

        start_time = time.perf_counter()

        search_kwargs: dict = {}
        chroma_filter = self._build_chroma_filter(
            document_id=document_id,
            page_start=page_start,
            page_end=page_end,
        )
        if chroma_filter:
            search_kwargs["filter"] = chroma_filter

        if strategy == RetrievalStrategy.SIMILARITY:
            results = self._similarity_search(query, top_k, search_kwargs)
        elif strategy == RetrievalStrategy.MMR:
            results = self._mmr_search(query, top_k, search_kwargs)
        elif strategy == RetrievalStrategy.HYBRID:
            results = self._hybrid_search(query, top_k, document_id)
        else:
            results = self._similarity_search(query, top_k, search_kwargs)
```
**Corrected detail:** the config defaults for `top_k` and `strategy` are applied
**here** (lines 74–75), not in the service facade.

### 📍 `app/rag/retriever.py` — lines 123–140 (`_similarity_search`)
```python
    def _similarity_search(
        self,
        query: str,
        top_k: int,
        search_kwargs: dict,
    ) -> list[tuple[Document, float]]:
        ...
        results = self._vector_store.store.similarity_search_with_relevance_scores(
            query=query,
            k=top_k,
            **search_kwargs,
        )
        return [(doc, max(0.0, min(1.0, score))) for doc, score in results]
```
- ChromaDB embeds the query, finds the `k` nearest chunks, returns `(Document, score)`.
- Line 140 clamps each score into `[0, 1]` (the fix for the earlier out-of-range warning).

## 7d. Context formatting — `app/rag/chain.py`

### 📍 `app/rag/chain.py` — lines 364–402 (`_format_context`)
```python
    @staticmethod
    def _format_context(
        results: list[tuple],
    ) -> tuple[str, list[SourceChunk]]:
        if not results:
            return "No relevant context found.", []

        context_parts: list[str] = []
        sources: list[SourceChunk] = []
        seen_pages: set[tuple[str, int]] = set()

        for doc, score in results:
            page = doc.metadata.get("page", 0)
            doc_id = doc.metadata.get("document_id", "")
            content = doc.page_content.strip()

            context_parts.append(f"[Source: Page {page}]\n{content}")

            key = (doc_id, page)
            if key not in seen_pages:
                seen_pages.add(key)
                sources.append(SourceChunk(
                    page=page,
                    content=content[:500],
                    score=round(score, 4) if score else None,
                ))

        context_str = "\n\n---\n\n".join(context_parts)
        return context_str, sources
```
- `context_str` is what the LLM sees (each chunk prefixed with `[Source: Page N]`,
  joined by `\n\n---\n\n`).
- `sources` is deduplicated by `(document_id, page)` and each `content` is truncated to
  500 chars for the API response.

## 7e. Prompt template — `app/rag/prompts.py`

### 📍 `app/rag/prompts.py` — lines 51–77 (`QA_SYSTEM` + `QA_PROMPT`)
```python
QA_SYSTEM = """\
You are a knowledgeable assistant that answers questions based on the \
provided document context. You are precise, helpful, and thorough.

CONTEXT (retrieved from indexed documents):
{context}

RULES:
1. Base your answer on the provided context above.
2. Synthesize information from all the context passages ...
...
8. Use clear, professional language.\
"""

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", QA_SYSTEM),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
```
- `{context}` is replaced by `context_str`; `{input}` by the question; the
  `chat_history` placeholder is filled by the (empty) history list.

## 7f. The LLM — `app/rag/llm.py`

### 📍 `app/rag/llm.py` — lines 22–35 (`_create_openai_llm`)
```python
def _create_openai_llm(settings: Settings) -> BaseChatModel:
    """Create an OpenAI chat model."""
    if not settings.openai_api_key:
        raise ConfigurationError(
            "OPENAI_API_KEY is required when llm_provider is 'openai'."
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.model_name,
        temperature=settings.llm_temperature,
        openai_api_key=settings.openai_api_key,
        streaming=True,  # Enable streaming for SSE support
    )
```
**Corrected details:** the constructor uses `model=` (not `model_name=`) and
`openai_api_key=` (not `api_key=`). It's created through a registry
(`_FACTORY_MAP`, lines 55–58) and cached by `@lru_cache` on `get_llm()` (line 61).
The `RAGChain` grabs it once in `__init__` (`self._llm = get_llm()`), so
`stream_answer` just calls `self._llm.astream(...)`.

---

# STEP 8 — Browser: reading the SSE stream back

### 📍 `app/static/index.html` — lines 817–859
```javascript
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let answerText = '';
    let sources = [];
    let msgEl = null;

    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop(); // keep incomplete line in buffer

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const jsonStr = line.slice(6).trim();
        if (!jsonStr) continue;

        try {
          const event = JSON.parse(jsonStr);

          if (event.type === 'sources') {
            sessionId = event.session_id;
            sources = event.sources || [];
            updateSessionDisplay();
          } else if (event.type === 'token') {
            if (!msgEl) {
              msgEl = appendMessage('assistant', '', sources);
            }
            answerText += event.content;
            msgEl.querySelector('.message-body').textContent = answerText;
            scrollToBottom();
          } else if (event.type === 'error') {
            if (!msgEl) msgEl = appendMessage('assistant', '', []);
            msgEl.querySelector('.message-body').textContent = `Error: ${event.detail}`;
          } else if (event.type === 'done') {
            sessionId = event.session_id;
            updateSessionDisplay();
          }
        } catch (e) { /* skip parse errors */ }
      }
    }
```
**Corrected details vs the old draft:**
- Uses a **manual `getReader()` + buffer** (not `EventSource`/`onmessage`).
- The `buffer`/`lines.pop()` trick handles SSE frames split across network chunks —
  the last incomplete line is carried over to the next read.
- On the **`sources`** event it captures `sessionId` (first place `sessionId` gets set)
  and stores the `sources` array.
- On each **`token`** event it lazily creates the assistant bubble (with the source
  tags) the first time, then appends `event.content` to `answerText`.
- On **`done`** it re-confirms `sessionId`. That variable is now non-null, so STEP 3
  will include `session_id` on the next question → multi-turn memory.

### 📍 `app/static/index.html` — lines 883–892 (how source tags render)
```javascript
  let sourcesHtml = '';
  if (sources && sources.length > 0) {
    sourcesHtml = `<div class="sources">${
      sources.map((s, i) => `<span class="source-tag"
        onmouseenter="showTooltip(event, ${esc2(JSON.stringify(s.content))})"
        onmouseleave="hideTooltip()">Page ${s.page}</span>`
      ).join('')
    }</div>`;
  }
```
Each source becomes a `Page N` tag; hovering shows the chunk text via `showTooltip`.

---

# One-screen summary (with line anchors)

```
Browser sendMessage()                 index.html:776
  └ build body {question[,session_id]} index.html:797
  └ POST /api/v1/chat/stream           index.html:801
        │
FastAPI chat_stream()                  routes.py:251
  └ Depends(get_chain)                 dependencies.py:28
  └ async for chunk in stream_answer   routes.py:258
  └ yield "data: {chunk}\n\n"          routes.py:263
        │
RAGChain.stream_answer()               chain.py:217
  ├ get_or_create_session              chain.py:243 → history.py:59
  ├ get_history                        chain.py:244 → history.py:69
  ├ _contextualize_question            chain.py:247 → chain.py:312
  ├ _vs_service.search                 chain.py:252 → vectorstore_service.py:78
  │     └ retriever.retrieve           retriever.py:46
  │           └ _similarity_search     retriever.py:123
  ├ _format_context                    chain.py:265 → chain.py:364
  ├ yield {"type":"sources"}           chain.py:268
  ├ QA_PROMPT.ainvoke                  chain.py:276 → prompts.py:73
  ├ self._llm.astream (tokens)         chain.py:283 → llm.py:22
  ├ yield {"type":"token"} per token   chain.py:287
  ├ add_exchange                       chain.py:300 → history.py:77
  └ yield {"type":"done"}              chain.py:303
        │
Browser SSE reader loop                index.html:817
  ├ 'sources' → set sessionId + tags   index.html:840
  ├ 'token'   → append to bubble       index.html:844
  └ 'done'    → confirm sessionId      index.html:854
```
