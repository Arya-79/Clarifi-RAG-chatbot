import { useEffect, useRef, useState } from 'react'
import MessageBubble from './MessageBubble'

const STARTERS = [
  'What is the interest rate, and how much will I repay in total?',
  'Are there any hidden charges, fees, or penalties?',
  'What happens if I miss an EMI payment?',
]

export default function ChatWindow({
  activeDocument,
  hasDocuments,
  messages,
  isStreaming,
  error,
  onSend,
  onStop,
  onReset,
}) {
  const [draft, setDraft] = useState('')
  const scrollRef = useRef(null)
  const textareaRef = useRef(null)

  // Follow the stream, but only while the reader is already at the bottom —
  // yanking the viewport away from someone scrolled up re-reading is worse
  // than letting new text arrive off-screen.
  useEffect(() => {
    const el = scrollRef.current
    if (!el) return
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 120
    if (nearBottom) el.scrollTop = el.scrollHeight
  }, [messages])

  const submit = (text) => {
    const value = (text ?? draft).trim()
    if (!value || isStreaming) return
    onSend(value)
    setDraft('')
    if (textareaRef.current) textareaRef.current.style.height = 'auto'
  }

  const canChat = hasDocuments

  return (
    <main className="chat">
      <header className="chat__head">
        <div>
          <span className="chat__scope">
            {activeDocument ? activeDocument.filename : 'All documents'}
          </span>
          <span className="chat__scopehint">
            {activeDocument
              ? 'Questions are answered from this file only'
              : 'Questions search everything indexed'}
          </span>
        </div>
        {messages.length > 0 && (
          <button type="button" className="ghost" onClick={onReset}>
            New conversation
          </button>
        )}
      </header>

      <div className="chat__scroll" ref={scrollRef}>
        {messages.length === 0 ? (
          <div className="empty">
            <h2 className="empty__title">
              Understand your loan before you sign.
            </h2>
            <p className="empty__body">
              {canChat
                ? 'Ask about interest, EMIs, fees or penalties in plain language. Every answer is grounded in your document — open a citation to see the exact page it came from.'
                : 'Add your loan agreement or policy on the left and this becomes a conversation about it.'}
            </p>
            {canChat && (
              <div className="empty__starters">
                {STARTERS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className="starter"
                    onClick={() => submit(s)}
                  >
                    {s}
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="thread">
            {messages.map((m, i) => (
              <MessageBubble key={i} message={m} />
            ))}
          </div>
        )}
      </div>

      {error && <p className="chat__error">{error}</p>}

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        <textarea
          ref={textareaRef}
          className="composer__input"
          value={draft}
          rows={1}
          disabled={!canChat}
          placeholder={
            canChat ? 'Ask about your loan or policy…' : 'Add a document to begin'
          }
          onChange={(e) => {
            setDraft(e.target.value)
            e.target.style.height = 'auto'
            e.target.style.height = `${Math.min(e.target.scrollHeight, 180)}px`
          }}
          onKeyDown={(e) => {
            // Enter sends, Shift+Enter breaks the line.
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
        />
        {isStreaming ? (
          <button type="button" className="send send--stop" onClick={onStop}>
            Stop
          </button>
        ) : (
          <button type="submit" className="send" disabled={!draft.trim()}>
            Ask
          </button>
        )}
      </form>
    </main>
  )
}
