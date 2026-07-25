#!/usr/bin/env bash
# End-to-end smoke test against a running server.
#
# Exercises the full path the React app uses: upload a PDF, confirm it is
# listed, stream an answer, and check that the three SSE event types all
# arrive. Run it after `make run` with a PDF path as the argument.
#
#   ./scripts/smoke.sh path/to/sample.pdf [http://localhost:8000]
set -euo pipefail

PDF="${1:?usage: smoke.sh <pdf-path> [base-url]}"
BASE="${2:-http://localhost:8000}"
API="$BASE/api/v1"

pass() { printf '  \033[32m✓\033[0m %s\n' "$1"; }
fail() { printf '  \033[31m✗\033[0m %s\n' "$1"; exit 1; }

echo "1. Health"
curl -fsS "$API/health" >/dev/null || fail "health check failed"
pass "server is up"

echo "2. Upload"
UPLOAD="$(curl -fsS -X POST "$API/upload" -F "file=@${PDF}")" || fail "upload failed"
DOC_ID="$(printf '%s' "$UPLOAD" | python3 -c 'import sys,json; print(json.load(sys.stdin)["document"]["id"])')"
[ -n "$DOC_ID" ] || fail "no document id in upload response"
pass "indexed as ${DOC_ID}"

echo "3. List"
printf '%s' "$(curl -fsS "$API/documents")" \
  | python3 -c "import sys,json; ds=json.load(sys.stdin)['documents']; sys.exit(0 if any(d['id']=='$DOC_ID' for d in ds) else 1)" \
  || fail "uploaded document is not in the list"
pass "appears in /documents"

echo "4. Stream"
STREAM="$(curl -fsS -N -X POST "$API/chat/stream" \
  -H 'Content-Type: application/json' \
  -d "{\"question\":\"What is this document about?\",\"document_id\":\"${DOC_ID}\"}")"

for TYPE in sources token done; do
  printf '%s' "$STREAM" | grep -q "\"type\": *\"${TYPE}\"" \
    || fail "no '${TYPE}' event in the stream"
  pass "received '${TYPE}' events"
done

SESSION="$(printf '%s' "$STREAM" | grep -o '"session_id": *"[^"]*"' | head -1 | cut -d'"' -f4)"
[ -n "$SESSION" ] || fail "no session_id returned"
pass "session ${SESSION}"

echo "5. Follow-up (history must carry over)"
curl -fsS -N -X POST "$API/chat/stream" \
  -H 'Content-Type: application/json' \
  -d "{\"question\":\"Summarise that in one sentence.\",\"session_id\":\"${SESSION}\",\"document_id\":\"${DOC_ID}\"}" \
  | grep -q '"type": *"done"' || fail "follow-up turn failed"
pass "multi-turn works"

echo
echo "All checks passed. Document ${DOC_ID} is still indexed —"
echo "delete it with: curl -X DELETE ${API}/documents/${DOC_ID}"
