import { useMemo, useState, useSyncExternalStore } from 'react';
import { Swatch } from '../components/Swatch';
import type { PointEngine } from './pointEngine';

/**
 * Two-level arXiv filter: each field (cs, math, …) expands to its own categories (cs.LG, …).
 * A field's box is checked when all of its categories are on, indeterminate when only some are.
 *
 * The engine holds the set of HIDDEN category indices, so the default of "everything on" is an
 * empty set and the common case costs nothing.
 */
export function CategoryTree({ engine }: { engine: PointEngine }) {
  // The engine owns the filter, so re-render when it changes -- otherwise the checkboxes and
  // the counter keep showing the state from before the click.
  useSyncExternalStore(engine.subscribe, engine.getVersion);
  const { fields, categories } = engine.data.meta;
  const hidden = engine.hiddenCategories;
  const [open, setOpen] = useState<Set<number>>(new Set());
  const [query, setQuery] = useState('');
  const [showing, setShowing] = useState(false); // phones only: whether the filter sheet is up

  // Categories grouped under their field, biggest field first, each group biggest-first.
  const groups = useMemo(() => {
    const byField = new Map<number, { index: number; code: string; name: string; papers: number }[]>();
    categories.forEach((c, index) => {
      const list = byField.get(c.field) ?? [];
      list.push({ index, code: c.code, name: c.name, papers: c.papers });
      byField.set(c.field, list);
    });
    return fields
      .map((f, fieldIndex) => ({
        fieldIndex,
        code: f.code,
        name: f.name,
        items: (byField.get(fieldIndex) ?? []).sort((a, b) => b.papers - a.papers),
      }))
      .filter((g) => g.items.length > 0)
      .sort((a, b) => {
        const pa = a.items.reduce((t, i) => t + i.papers, 0);
        const pb = b.items.reduce((t, i) => t + i.papers, 0);
        return pb - pa;
      });
  }, [fields, categories]);

  const term = query.trim().toLowerCase();
  const matches = (c: { code: string; name: string }) =>
    !term || c.code.toLowerCase().includes(term) || c.name.toLowerCase().includes(term);

  const apply = (next: Set<number>) => engine.setHiddenCategories(next);

  const toggleCategory = (index: number) => {
    const next = new Set(hidden);
    if (next.has(index)) next.delete(index);
    else next.add(index);
    apply(next);
  };

  const toggleField = (items: { index: number }[]) => {
    const allOn = items.every((i) => !hidden.has(i.index));
    const next = new Set(hidden);
    for (const i of items) {
      if (allOn) next.add(i.index);
      else next.delete(i.index);
    }
    apply(next);
  };

  const shown = engine.shownCount;
  const total = engine.data.meta.count;

  return (
    <>
    <button id="filters-toggle" type="button" aria-expanded={showing} onClick={() => setShowing(!showing)}>
      Filter fields{hidden.size > 0 && ' •'}
    </button>
    <div id="filters" className={showing ? 'open' : undefined}>
      <button id="filters-close" type="button" aria-label="Close filters" onClick={() => setShowing(false)}>
        ×
      </button>
      <div className="filters-head">
        <h2>Filter by arXiv field</h2>
        <p>
          {shown.toLocaleString()} of {total.toLocaleString()} papers
        </p>
        <p>
          <button type="button" className="linklike" disabled={hidden.size === 0} onClick={() => apply(new Set())}>
            Enable all
          </button>
          {' · '}
          <button
            type="button"
            className="linklike"
            disabled={hidden.size === categories.length}
            onClick={() => apply(new Set(categories.map((_, i) => i)))}
          >
            Disable all
          </button>
        </p>
        <input
          type="search"
          placeholder="Find a category…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      <div className="filters-body">
        {groups.map((g) => {
          const visibleItems = g.items.filter(matches);
          if (visibleItems.length === 0) return null;
          const on = g.items.filter((i) => !hidden.has(i.index)).length;
          const expanded = open.has(g.fieldIndex) || term.length > 0;
          return (
            <div className="field-group" key={g.code}>
              <div className="field-row">
                <input
                  type="checkbox"
                  checked={on > 0}
                  ref={(el) => {
                    if (el) el.indeterminate = on > 0 && on < g.items.length;
                  }}
                  onChange={() => toggleField(g.items)}
                  aria-label={`Toggle ${g.name}`}
                />
                <Swatch color={engine.fieldCss(g.fieldIndex)} />
                <button
                  type="button"
                  className="field-name"
                  onClick={() => {
                    const next = new Set(open);
                    if (next.has(g.fieldIndex)) next.delete(g.fieldIndex);
                    else next.add(g.fieldIndex);
                    setOpen(next);
                  }}
                  aria-expanded={expanded}
                >
                  <span className="caret">{expanded ? '▾' : '▸'}</span>
                  {g.name}
                  <span className="count">{g.items.length}</span>
                </button>
              </div>
              {expanded && (
                <ul className="cat-list">
                  {visibleItems.map((c) => (
                    <li key={c.code}>
                      <label>
                        <input
                          type="checkbox"
                          checked={!hidden.has(c.index)}
                          onChange={() => toggleCategory(c.index)}
                        />
                        <span className="cat-code">{c.code}</span>
                        {/* Categories outside the name table fall back to their code, which
                            would otherwise print twice. */}
                        <span className="cat-name">{c.name === c.code ? '' : c.name}</span>
                        <span className="count">{c.papers.toLocaleString()}</span>
                      </label>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          );
        })}
      </div>
    </div>
    </>
  );
}
