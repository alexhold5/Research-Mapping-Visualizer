import { useEngineState } from '../hooks/useEngineState';
import type { Engine } from '../lib/engine';

/**
 * Touch screens only (the engine never sets a preview otherwise): after a first tap on a bubble or a citation line,
 * shows what its hover tooltip would, plus a button that does what clicking it does. Tapping it again does too.
 */
export function PreviewCard({ engine }: { engine: Engine }) {
  useEngineState(engine);
  const p = engine.preview;
  if (!p) return null;
  return (
    <div id="preview-card" role="dialog" aria-label="Preview">
      <button id="preview-close" type="button" aria-label="Close" onClick={() => engine.clearPreview()}>
        ×
      </button>
      {p.kind === 'node' ? (
        // The engine's tooltip HTML: every piece of data in it is escaped (escapeHtml) when it is built.
        <div className="preview-body" dangerouslySetInnerHTML={{ __html: p.html }} />
      ) : (
        <div className="preview-body">
          {p.verb} <b>{p.title}</b>
        </div>
      )}
      <button id="preview-go" type="button" onClick={() => engine.confirmPreview()}>
        {p.action} →
      </button>
    </div>
  );
}
