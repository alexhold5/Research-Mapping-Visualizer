import { useEffect, useRef } from 'react';
import type { PointEngine } from './pointEngine';

const TICKS = 12; // more than the year range ever needs; spares are hidden

/**
 * Year labels beside the time-axis rod, plus a dial showing how far the map has been spun.
 *
 * Positions come from the engine every frame rather than through React state: the camera moves
 * on every pointer event while spinning, and re-rendering a component tree at that rate to move
 * a dozen labels would be wasteful. The nodes are created once and only their transforms change.
 */
export function AxisIndicator({ engine }: { engine: PointEngine }) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const labelRefs = useRef<(HTMLDivElement | null)[]>([]);
  const dialRef = useRef<HTMLDivElement>(null);
  const needleRef = useRef<SVGLineElement>(null);

  useEffect(() => {
    let frame = 0;
    const tick = () => {
      frame = requestAnimationFrame(tick);
      const { ticks, azimuth, raised } = engine.axisReadout();
      const wrap = wrapRef.current;
      const dial = dialRef.current;
      if (wrap) wrap.style.opacity = raised ? '1' : '0';
      if (dial) dial.style.opacity = raised ? '1' : '0';
      if (!raised) return;
      for (let i = 0; i < TICKS; i++) {
        const el = labelRefs.current[i];
        if (!el) continue;
        const t = ticks[i];
        if (!t) {
          el.style.display = 'none';
          continue;
        }
        el.style.display = '';
        el.textContent = String(t.year);
        el.style.transform = `translate(${Math.round(t.x) + 10}px, ${Math.round(t.y) - 11}px)`;
      }
      if (needleRef.current) {
        needleRef.current.setAttribute('transform', `rotate(${(azimuth * 180) / Math.PI} 26 26)`);
      }
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [engine]);

  return (
    <>
      <div id="axis-labels" ref={wrapRef} aria-hidden="true">
        {Array.from({ length: TICKS }, (_, i) => (
          <div
            className="axis-tick"
            key={i}
            ref={(el) => {
              labelRefs.current[i] = el;
            }}
          />
        ))}
      </div>
      <div id="spin-dial" ref={dialRef}>
        <svg width="52" height="52" viewBox="0 0 52 52" aria-label="Map rotation">
          <circle cx="26" cy="26" r="21" fill="rgba(11,13,18,0.72)" stroke="rgba(255,255,255,0.18)" />
          <line x1="26" y1="26" x2="26" y2="8" stroke="#5FB4FF" strokeWidth="2.5" strokeLinecap="round" ref={needleRef} />
          <circle cx="26" cy="26" r="2.5" fill="#E8EBF2" />
        </svg>
        <button type="button" onClick={() => engine.resetSpin()}>
          Face front
        </button>
      </div>
    </>
  );
}
