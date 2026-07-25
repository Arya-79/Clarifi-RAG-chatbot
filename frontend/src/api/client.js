/**
 * API client for the RAG backend.
 *
 * All network access lives here rather than inside components. Components
 * describe what they want; this module knows how to get it. That keeps
 * fetch logic, error shapes, and the SSE parser in one testable place.
 */

const API = '/api/v1'

/** Error carrying the HTTP status, so callers can branch on it. */
export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request(path, options = {}) {
  const res = await fetch(`${API}${path}`, options)
  if (!res.ok) {
    // The API returns { detail } on errors; fall back to the status
    // text if the body isn't JSON (e.g. a proxy returned HTML).
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail || detail
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(detail, res.status)
  }
  return res.status === 204 ? null : res.json()
}

export const listDocuments = () => request('/documents')

export const deleteDocument = (id) =>
  request(`/documents/${id}`, { method: 'DELETE' })

export function uploadDocument(file, { onProgress } = {}) {
  // XMLHttpRequest rather than fetch: fetch still has no upload progress
  // events, and a 50 MB PDF on a slow connection needs a progress bar.
  return new Promise((resolve, reject) => {
    const form = new FormData()
    form.append('file', file)

    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API}/upload`)

    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) {
        onProgress(Math.round((e.loaded / e.total) * 100))
      }
    }

    xhr.onload = () => {
      let body = {}
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body)
      else reject(new ApiError(body.detail || 'Upload failed', xhr.status))
    }

    xhr.onerror = () => reject(new ApiError('Network error during upload', 0))
    xhr.send(form)
  })
}

/**
 * Stream an answer from the server over Server-Sent Events.
 *
 * EventSource can't be used here because it only issues GET requests and
 * this endpoint is a POST with a JSON body. So we read the response body
 * as a stream and parse the SSE framing manually.
 *
 * Callbacks: onSources, onToken, onDone, onError.
 * Returns an abort function so the caller can cancel mid-stream.
 */
export function streamChat(
  { question, sessionId, documentId },
  { onSources, onToken, onDone, onError } = {},
) {
  const controller = new AbortController()

  const body = { question }
  // Omit keys entirely rather than sending null — the API treats a
  // missing session_id as "start a new conversation".
  if (sessionId) body.session_id = sessionId
  if (documentId) body.document_id = documentId

  ;(async () => {
    try {
      const res = await fetch(`${API}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: controller.signal,
      })

      if (!res.ok || !res.body) {
        throw new ApiError(`Stream failed (${res.status})`, res.status)
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })

        // SSE frames are separated by a blank line. Anything after the
        // last separator is a partial frame — leave it in the buffer
        // until the rest of it arrives.
        const frames = buffer.split('\n\n')
        buffer = frames.pop() ?? ''

        for (const frame of frames) {
          const line = frame.trim()
          if (!line.startsWith('data:')) continue

          let event
          try {
            event = JSON.parse(line.slice(5).trim())
          } catch {
            continue // skip malformed frame rather than killing the stream
          }

          switch (event.type) {
            case 'sources':
              onSources?.(event)
              break
            case 'token':
              onToken?.(event.content)
              break
            case 'done':
              onDone?.(event)
              break
            case 'error':
              onError?.(new ApiError(event.detail, 500))
              break
          }
        }
      }
    } catch (err) {
      // An abort is a deliberate user action, not a failure to report.
      if (err.name !== 'AbortError') onError?.(err)
    }
  })()

  return () => controller.abort()
}
