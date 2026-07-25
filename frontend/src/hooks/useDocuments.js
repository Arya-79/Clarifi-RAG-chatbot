import { useCallback, useEffect, useState } from 'react'
import { deleteDocument, listDocuments, uploadDocument } from '../api/client'

/**
 * Owns the list of indexed documents and the upload lifecycle.
 *
 * Extracted into a hook so the components that render documents stay
 * purely presentational, and so this logic can be tested without
 * mounting any UI.
 */
export function useDocuments() {
  const [documents, setDocuments] = useState([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [error, setError] = useState(null)

  const refresh = useCallback(async () => {
    try {
      const data = await listDocuments()
      setDocuments(Array.isArray(data) ? data : (data?.documents ?? []))
      setError(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const upload = useCallback(
    async (file) => {
      setUploading(true)
      setUploadProgress(0)
      setError(null)
      try {
        await uploadDocument(file, { onProgress: setUploadProgress })
        await refresh()
        return true
      } catch (err) {
        setError(err.message)
        return false
      } finally {
        setUploading(false)
        setUploadProgress(0)
      }
    },
    [refresh],
  )

  const remove = useCallback(async (id) => {
    // Optimistic removal: the row disappears immediately instead of
    // after a round trip. If the request fails we restore it.
    const snapshot = documents
    setDocuments((docs) => docs.filter((d) => d.id !== id))
    try {
      await deleteDocument(id)
    } catch (err) {
      setDocuments(snapshot)
      setError(err.message)
    }
  }, [documents])

  return {
    documents,
    loading,
    uploading,
    uploadProgress,
    error,
    upload,
    remove,
    refresh,
  }
}
