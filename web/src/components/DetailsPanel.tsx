import { useEffect, useRef, useState } from 'react';
import { useEngineState } from '../hooks/useEngineState';
import type { Engine } from '../lib/engine';
import { stripPrefix } from '../lib/html';
import { Swatch } from './Swatch';

const MAX_AUTHORS = 8;

/**
 * The right panel: everything about the selected paper. On phones it is a sheet at the bottom of the screen
 * that can be collapsed to just the title, to see more of the map (see the @media rules in styles.css).
 */
export function DetailsPanel({ engine }: { engine: Engine }) {
  useEngineState(engine);
  const paper = engine.detailsFor;
  const ref = useRef<HTMLElement>(null);
  const [collapsed, setCollapsed] = useState(false); // phones only

  // Start at the top, expanded, whenever a different paper is opened.
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = 0;
    setCollapsed(false);
  }, [paper?.id]);

  const cluster = paper?.bubble.cluster;
  const loading = engine.detailsLoading; // drill-down maps fetch authors and abstracts when a paper is opened
  const extraAuthors = paper ? paper.authors.length - MAX_AUTHORS : 0;

  return (
    <aside id="details" ref={ref} hidden={!paper} className={collapsed ? 'collapsed' : undefined} aria-live="polite">
      <button
        id="details-collapse"
        type="button"
        aria-label={collapsed ? 'Show details' : 'Hide details'}
        aria-expanded={!collapsed}
        onClick={() => setCollapsed(!collapsed)}
      >
        {collapsed ? '▴' : '▾'}
      </button>
      <button id="details-close" type="button" aria-label="Close details" title="Close (Esc)" onClick={() => engine.closeDetails()}>
        ×
      </button>
      {paper && cluster && (
        <>
          {/* While collapsed (phones), tapping the title brings the details back. */}
          <h2 id="details-title" onClick={() => collapsed && setCollapsed(false)}>{paper.title}</h2>
          <p id="details-meta">
            {paper.date ?? 'Unknown date'} · {paper.category}
          </p>
          <div id="details-stats">
            <div>
              <b>{paper.citations.toLocaleString()}</b>
              <span>citations</span>
            </div>
            <div>
              <b>{paper.influence.toFixed(2)}</b>
              <span>influence</span>
            </div>
          </div>
          <p id="details-cluster">
            <Swatch color={engine.fieldHelpers.clusterColor(cluster)} />
            {stripPrefix(cluster.title)}
          </p>
          <h3>Authors</h3>
          <p id="details-authors">
            {loading ? 'Loading…' : paper.authors.slice(0, MAX_AUTHORS).join(', ') || 'Unknown'}
            {!loading && extraAuthors > 0 ? ` and ${extraAuthors} more` : ''}
          </p>
          <h3>Abstract</h3>
          <p id="details-abstract">{loading ? 'Loading…' : paper.abstract || 'No abstract available.'}</p>
          {!loading && paper.abstractTruncated && <p className="hint">Shortened here; the full abstract is on arXiv.</p>}
          <a id="details-link" href={`https://arxiv.org/abs/${paper.arxivId}`} target="_blank" rel="noopener noreferrer">
            View on arXiv ↗
          </a>
        </>
      )}
    </aside>
  );
}
