import { useCallback, useRef, useState } from 'react'

const MAX_MB = 50

/**
 * Drop target and file picker for PDFs.
 *
 * Validation happens here rather than server-side-only so the user gets
 * an answer instantly instead of after uploading 50 MB.
 */
export default function UploadZone({ uploading, progress, onUpload }) {
  const [dragging, setDragging] = useState(false)
  const [localError, setLocalError] = useState(null)
  const inputRef = useRef(null)

  const handleFile = useCallback(
    (file) => {
      if (!file) return
      if (!file.name.toLowerCase().endsWith('.pdf')) {
        setLocalError('Only PDF files can be indexed.')
        return
      }
      if (file.size > MAX_MB * 1024 * 1024) {
        setLocalError(`That file is over ${MAX_MB} MB. Split it and try again.`)
        return
      }
      setLocalError(null)
      onUpload(file)
    },
    [onUpload],
  )

  return (
    <div className="upload">
      <div
        className={`upload__zone${dragging ? ' is-dragging' : ''}${uploading ? ' is-busy' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          handleFile(e.dataTransfer.files?.[0])
        }}
        onClick={() => !uploading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            if (!uploading) inputRef.current?.click()
          }
        }}
        role="button"
        tabIndex={0}
        aria-label="Add your loan or policy PDF"
      >
        {uploading ? (
          <>
            <span className="upload__label">Indexing… {progress}%</span>
            <div
              className="upload__bar"
              role="progressbar"
              aria-valuenow={progress}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div className="upload__fill" style={{ width: `${progress}%` }} />
            </div>
          </>
        ) : (
          <>
            <span className="upload__label">Add your loan / policy PDF</span>
            <span className="upload__hint">Drop it here, or click to browse</span>
          </>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="application/pdf,.pdf"
        hidden
        onChange={(e) => {
          handleFile(e.target.files?.[0])
          e.target.value = ''
        }}
      />

      {localError && <p className="upload__error">{localError}</p>}
    </div>
  )
}
