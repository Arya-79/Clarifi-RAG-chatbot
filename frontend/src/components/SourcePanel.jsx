import { useState } from 'react'

/**
 * Citations for one answer.
 *
 * Each chunk is collapsed to its page number by default — a wall of
 * retrieved text competes with the answer. Expanding a citation shows the
 * exact passage the model was given, which is how a reader verifies a claim.
 */
export default function SourcePanel({ sources }) {
  const [openIndex, setOpenIndex] = useState(null)
  if (!sources?.length) return null

  return (
    <div className="sources">
      <span className="sources__label">Grounded in</span>
      <div className="sources__tags">
        {sources.map((source, i) => (
          <button
            key={i}
            type="button"
            className={`chip${openIndex === i ? ' is-open' : ''}`}
            onClick={() => setOpenIndex(openIndex === i ? null : i)}
            aria-expanded={openIndex === i}
          >
            <span className="chip__page">p.{source.page}</span>
            {typeof source.score === 'number' && (
              <span className="chip__score">{source.score.toFixed(2)}</span>
            )}
          </button>
        ))}
      </div>
      {openIndex !== null && (
        <blockquote className="sources__excerpt">
          {sources[openIndex].content}
        </blockquote>
      )}
    </div>
  )
}
