import { useCallback, useState } from 'react'
import DocumentSidebar from './components/DocumentSidebar'
import ChatWindow from './components/ChatWindow'
import { useChat } from './hooks/useChat'
import { useDocuments } from './hooks/useDocuments'

export default function App() {
  const docs = useDocuments()
  const chat = useChat()
  const [activeId, setActiveId] = useState(null)

  // Switching documents starts a new conversation: history from one PDF
  // would be misleading context for questions about another.
  const selectDocument = useCallback(
    (id) => {
      const next = activeId === id ? null : id
      if (next === activeId) return
      setActiveId(next)
      chat.reset()
    },
    [activeId, chat],
  )

  const removeDocument = useCallback(
    async (id) => {
      if (activeId === id) {
        setActiveId(null)
        chat.reset()
      }
      await docs.remove(id)
    },
    [activeId, chat, docs],
  )

  const active = docs.documents.find((d) => d.id === activeId) || null

  return (
    <div className="shell">
      <DocumentSidebar
        documents={docs.documents}
        loading={docs.loading}
        uploading={docs.uploading}
        uploadProgress={docs.uploadProgress}
        error={docs.error}
        activeId={activeId}
        onUpload={docs.upload}
        onSelect={selectDocument}
        onRemove={removeDocument}
      />
      <ChatWindow
        activeDocument={active}
        hasDocuments={docs.documents.length > 0}
        messages={chat.messages}
        isStreaming={chat.isStreaming}
        error={chat.error}
        onSend={(q) => chat.send(q, activeId)}
        onStop={chat.stop}
        onReset={chat.reset}
      />
    </div>
  )
}
