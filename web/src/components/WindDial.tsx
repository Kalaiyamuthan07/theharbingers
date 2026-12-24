/** Compass with an arrow pointing where the wind is blowing TO. North is up, like the maps. */
export function WindDial({ fromDeg, speed }: { fromDeg: number; speed: number }) {
  return (
    <div className="wind-dial">
      <svg viewBox="0 0 60 60" width="60" height="60" role="img"
        aria-label={`Wind from ${Math.round(fromDeg)} degrees at ${speed.toFixed(1)} metres per second`}>
        <circle cx="30" cy="30" r="21" fill="none" stroke="var(--border-strong)" />
        <text x="30" y="7" textAnchor="middle" fontSize="8" fill="var(--text-secondary)">N</text>
        <g transform={`rotate(${fromDeg + 180} 30 30)`}>
          <line x1="30" y1="45" x2="30" y2="20" stroke="var(--accent-signal)" strokeWidth="3" />
          <path d="M30 12 L36 23 L24 23 Z" fill="var(--accent-signal)" />
        </g>
      </svg>
      <div>
        <div className="micro-label">Wind from</div>
        <div className="mono wind-value">{Math.round(fromDeg)}°</div>
        <div className="mono wind-speed">{speed.toFixed(1)} m/s</div>
      </div>
    </div>
  );
}
