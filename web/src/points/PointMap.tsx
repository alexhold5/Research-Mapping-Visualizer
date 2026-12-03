import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { stripPrefix } from './util';
import { AxisIndicator } from './AxisIndicator';
import { CategoryTree } from './CategoryTree';
import { loadPoints } from './data';
import { createPointEngine } from './pointEngine';
import type { PointEngine, PointView } from './pointEngine';
import type { PointData } from './types';

type LoadState = { status: 'loading' } | { status: 'ready'; data: PointData } | { status: 'error'; message: string };

const usePointEngine = (engine: PointEngine) => useSyncExternalStore(engine.subscribe, engine.getVersion);

/** The global view: every paper as a dot, for seeing how arXiv clusters. Data comes from export_points.py. */
export function PointMap({ onOpenCluster }: { onOpenCluster?: (clusterId: number) => void }) {
  const [state, setState] = useState<LoadState>({ status: 'loading' });

  useEffect(() => {
    let cancelled = false;
    loadPoints()
      .then((data) => !cancelled && setState({ status: 'ready', data }))
      .catch((err: Error) => {
        console.error(err);
        if (!cancelled) setState({ status: 'error', message: err.message });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (state.status === 'ready') return <PointScene data={state.data} onOpenCluster={onOpenCluster} />;
  return (
    <div id="hud" className="loading">
      <h1>Research Map · global view</h1>
      <p id="stats">
        {state.status === 'loading'
          ? 'Loading every paper…'
          : `Failed to load data: ${state.message}. Run "python export_points.py" from the repo root first.`}
      </p>
    </div>
  );
}

/**
 * Where the user was in the global view when they last left it (by opening a cluster, the view switch, or the back
 * button). Opening the global view again returns there. Lasts until the page is reloaded.
 */
let savedView: PointView | null = null;

function PointScene({ data, onOpenCluster }: { data: PointData; onOpenCluster?: (clusterId: number) => void }) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [engine, setEngine] = useState<PointEngine | null>(null);
  // The engine is built once per dataset; it calls the latest callback through this ref.
  const openRef = useRef(onOpenCluster);
  openRef.current = onOpenCluster;

  useEffect(() => {
    const e = createPointEngine(containerRef.current!, data, {
      onOpenCluster: (id) => openRef.current?.(id),
      initialView: savedView,
    });
    setEngine(e);
    if (import.meta.env.DEV) (window as unknown as { pointEngine: typeof e }).pointEngine = e; // for debugging in the console
    return () => {
      savedView = e.getView();
      e.destroy();
      setEngine(null);
    };
  }, [data]);

  return (
    <>
      <div id="graph" ref={containerRef} />
      {engine && (
        <>
          <PointHud engine={engine} />
          <CategoryTree engine={engine} />
          <AxisIndicator engine={engine} />
          <HoverTip engine={engine} />
        </>
      )}
    </>
  );
}

function PointHud({ engine }: { engine: PointEngine }) {
  usePointEngine(engine);
  const { meta } = engine.data;
  const noiseShare = Math.round((100 * meta.noisePapers) / meta.count);
  const [open, setOpen] = useState(false); // phones only: whether the pop-up is showing

  return (
    <>
    <button id="hud-toggle" type="button" aria-label="Map info" aria-expanded={open} onClick={() => setOpen(!open)}>
      i
    </button>
    <div id="hud" className={`collapsible${open ? ' open' : ''}`} style={{ pointerEvents: 'auto' }}>
      <button id="hud-close" type="button" aria-label="Close" onClick={() => setOpen(false)}>
        ×
      </button>
      <h1>Research Map · global view</h1>
      <p id="stats">
        {meta.count.toLocaleString()} papers · {meta.clusters.length.toLocaleString()} clusters ·{' '}
        {meta.noisePapers.toLocaleString()} unclustered ({noiseShare}%)
      </p>
      <p className="hint">
        Every paper is a dot, coloured by {engine.colorByField ? 'its arXiv group' : 'its cluster'}; grey haze = unclustered. Hover or tap a dot to see its
        cluster; click it (or tap it again) to open that cluster in the Clustered View, where you can see its papers.
      </p>
      <p className="hint">
        Drawing <b>{engine.drawn.toLocaleString()}</b> of {meta.count.toLocaleString()} dots (
        {Math.round((100 * engine.drawn) / meta.count)}%). Dense and sparse parts of the map are thinned to the
        same on-screen spacing, keeping the most influential paper in each patch, so nothing clogs. Zoom in for
        more, out for fewer.
      </p>
      <label className="hint" style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
        <input type="checkbox" checked={engine.timeAxis} onChange={(e) => engine.setTimeAxis(e.target.checked)} />
        <span>
          Time axis: lift papers by submission year ({meta.yearMin}–{meta.yearMax})
          {engine.timeAxis && <>; <b>drag to spin</b></>}
        </span>
      </label>
      <p className="hint">
        <a href="#" onClick={(e) => { e.preventDefault(); engine.resetView(); }} style={{ color: 'inherit' }}>
          reset view
        </a>
      </p>
    </div>
    </>
  );
}

function HoverTip({ engine }: { engine: PointEngine }) {
  usePointEngine(engine);
  const h = engine.hovered;
  if (!h) return null;
  const c = engine.clusterOf(h.index);
  const year = engine.data.year[h.index];
  return (
    <div
      style={{
        position: 'fixed',
        // Open toward the middle of the screen, so it isn't squeezed against the right edge of a phone.
        ...(h.screenX > window.innerWidth / 2 ? { right: window.innerWidth - h.screenX + 14 } : { left: h.screenX + 14 }),
        top: h.screenY + 14,
        maxWidth: 'min(360px, 60vw)',
        padding: '6px 9px',
        background: 'rgba(15, 18, 26, 0.92)',
        border: '1px solid rgba(255, 255, 255, 0.12)',
        borderRadius: 6,
        fontSize: 12,
        lineHeight: 1.4,
        pointerEvents: 'none',
      }}
    >
      <div style={{ color: engine.paperCss(h.index) }}>{c ? stripPrefix(c.title) : 'Unclustered'}</div>
      <div style={{ color: '#8b92a5', marginTop: 2 }}>
        {engine.fieldOf(h.index)}
        {year > 0 && ` · ${year}`}
      </div>
      {c && (
        <div style={{ color: '#8b92a5', marginTop: 2 }}>
          {h.touch ? 'Tap again to open this cluster' : 'Click to open this cluster'} in the Clustered View
        </div>
      )}
    </div>
  );
}
