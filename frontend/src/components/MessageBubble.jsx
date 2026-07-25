import SourcePanel from './SourcePanel'

export default function MessageBubble({ message }) {
  const isUser = message.role === 'user'

  return (
    <article className={`msg msg--${isUser ? 'user' : 'assistant'}`}>
      <span className="msg__who">{isUser ? 'You' : 'ClariFi'}</span>
      <div className="msg__body">
        {message.content}
        {message.pending && !message.content && (
          <span className="cursor" aria-label="Thinking" />
        )}
      </div>
      {!isUser && <SourcePanel sources={message.sources} />}
    </article>
  )
}
