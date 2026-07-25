import UploadZone from './UploadZone'

function formatSize(bytes) {
  if (!bytes) return '—'
  const mb = bytes / (1024 * 1024)
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`
}

export default function DocumentSidebar({
  documents,
  loading,
  uploading,
  uploadProgress,
  error,
  activeId,
  onUpload,
  onSelect,
  onRemove,
}) {
  return (
    <aside className="sidebar">
      <header className="sidebar__head">
        <h1 className="wordmark">
          Clari<em>Fi</em>
        </h1>
        <p className="sidebar__tagline">Financial documents, made clear — in plain language.</p>
      </header>

      <UploadZone
        uploading={uploading}
        progress={uploadProgress}
        onUpload={onUpload}
      />

      <div className="sidebar__listhead">
        <span>Indexed</span>
        <span className="count">{documents.length}</span>
      </div>

      {error && <p className="sidebar__error">{error}</p>}

      {loading ? (
        <p className="sidebar__muted">Loading documents…</p>
      ) : documents.length === 0 ? (
        <p className="sidebar__muted">
          No documents yet. Add your loan or policy PDF to start asking questions.
        </p>
      ) : (
        <ul className="doclist">
          {documents.map((doc) => {
            const isActive = doc.id === activeId
            return (
              <li key={doc.id}>
                <div className={`doc${isActive ? ' is-active' : ''}`}>
                  <button
                    type="button"
                    className="doc__main"
                    onClick={() => onSelect(doc.id)}
                    aria-pressed={isActive}
                  >
                    <span className="doc__name">{doc.filename}</span>
                    <span className="doc__meta">
                      {doc.page_count} pp · {doc.chunk_count} chunks ·{' '}
                      {formatSize(doc.file_size_bytes)}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="doc__remove"
                    onClick={() => onRemove(doc.id)}
                    aria-label={`Remove ${doc.filename}`}
                    title="Remove"
                  >
                    ×
                  </button>
                </div>
              </li>
            )
          })}
        </ul>
      )}

      <footer className="sidebar__foot">
        Select a document to ask about just that one. With none selected,
        every uploaded document is searched.
      </footer>
    </aside>
  )
}
