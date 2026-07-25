import { useCallback, useRef, useState } from 'react'
import { streamChat } from '../api/client'

/**
 * Owns conversation state and the streaming lifecycle.
 *
 * Streaming into React state naively means one re-render per token,
 * which is roughly 60 renders a second on a fast model. Instead, tokens
 * accumulate in a ref and are flushed to state on an animation frame,
 * so the UI updates at most once per painted frame regardless of how
 * fast tokens arrive.
 */
export function useChat() {
  const [messages, setMessages] = useState([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [sessionId, setSessionId] = useState(null)
  const [error, setError] = useState(null)

  const abortRef = useRef(null)
  const bufferRef = useRef('')
  const frameRef = useRef(null)

  const flush = useCallback(() => {
    frameRef.current = null
    const text = bufferRef.current
    setMessages((prev) => {
      const next = [...prev]
      const last = next[next.length - 1]
      if (last?.role === 'assistant') {
        next[next.length - 1] = { ...last, content: text, pending: false }
      }
      return next
    })
  }, [])

  const scheduleFlush = useCallback(() => {
    if (frameRef.current !== null) return
    frameRef.current = requestAnimationFrame(flush)
  }, [flush])

  const send = useCallback(
    (question, documentId) => {
      const trimmed = question.trim()
      if (!trimmed || isStreaming) return

      setError(null)
      setIsStreaming(true)
      bufferRef.current = ''

      setMessages((prev) => [
        ...prev,
        { role: 'user', content: trimmed },
        { role: 'assistant', content: '', sources: [], pending: true },
      ])

      abortRef.current = streamChat(
        { question: trimmed, sessionId, documentId },
        {
          onSources: (event) => {
            if (event.session_id) setSessionId(event.session_id)
            setMessages((prev) => {
              const next = [...prev]
              const last = next[next.length - 1]
              if (last?.role === 'assistant') {
                next[next.length - 1] = { ...last, sources: event.sources || [] }
              }
              return next
            })
          },
          onToken: (token) => {
            bufferRef.current += token
            scheduleFlush()
          },
          onDone: (event) => {
            if (frameRef.current) cancelAnimationFrame(frameRef.current)
            frameRef.current = null
            flush()
            if (event.session_id) setSessionId(event.session_id)
            setIsStreaming(false)
          },
          onError: (err) => {
            if (frameRef.current) cancelAnimationFrame(frameRef.current)
            frameRef.current = null
            setError(err.message)
            setIsStreaming(false)
            setMessages((prev) => {
              const next = [...prev]
              const last = next[next.length - 1]
              // Drop an assistant bubble that never received any text,
              // rather than leaving an empty message on screen.
              if (last?.role === 'assistant' && !last.content) next.pop()
              return next
            })
          },
        },
      )
    },
    [isStreaming, sessionId, scheduleFlush, flush],
  )

  const stop = useCallback(() => {
    abortRef.current?.()
    setIsStreaming(false)
  }, [])

  const reset = useCallback(() => {
    abortRef.current?.()
    setMessages([])
    setSessionId(null)
    setIsStreaming(false)
    setError(null)
  }, [])

  return { messages, isStreaming, sessionId, error, send, stop, reset }
}
