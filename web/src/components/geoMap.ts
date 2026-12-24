/** Shared 64x64 map drawing. Data row 0 is the southern edge, so rows are flipped on screen. */

export const GRID = 64;
const CELL = 8;

export interface MapOrder {
  unit_id: string;
  target: [number, number];
  action_type: string;
  path?: [number, number][];
}

export interface MapRecon {
  cell_id: string;
  target: [number, number];
}

export interface MapReport {
  cell_id: string;
  state: string;
}

export interface MapOverlay {
  orders?: MapOrder[];
  recon?: MapRecon[];
  reports?: MapReport[];
}

/** Position along the route, 0 at the station and 1 at the target. */
function along(path: [number, number][], t: number): [number, number] {
  const f = Math.max(0, Math.min(1, t)) * (path.length - 1);
  const i = Math.min(path.length - 2, Math.floor(f));
  if (i < 0) return path[0];
  const k = f - i;
  return [
    path[i][0] + (path[i + 1][0] - path[i][0]) * k,
    path[i][1] + (path[i + 1][1] - path[i][1]) * k,
  ];
}

const px = (c: number) => (c + 0.5) * CELL;
const py = (r: number) => (GRID - 1 - r + 0.5) * CELL;

export function drawFireMap(
  canvas: HTMLCanvasElement | null,
  grid: number[][],
  color: (p: number) => string,
  observed: number[][] | null,
  overlay: MapOverlay = {},
  progress = 1
) {
  const ctx = canvas?.getContext("2d");
  if (!canvas || !ctx || !grid.length) return;
  canvas.width = GRID * CELL;
  canvas.height = GRID * CELL;

  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) {
      const x = c * CELL;
      const y = (GRID - 1 - r) * CELL;
      ctx.fillStyle = color(grid[r][c]);
      ctx.fillRect(x, y, CELL, CELL);
      if (observed && observed[r][c] === 0) {
        ctx.strokeStyle = "#3a4450";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, y + CELL);
        ctx.lineTo(x + CELL, y);
        ctx.stroke();
      }
    }
  }

  for (const z of overlay.recon ?? []) {
    ctx.strokeStyle = "#5aa9ff";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(px(z.target[1]) - 20, py(z.target[0]) - 20, 40, 40);
    ctx.setLineDash([]);
  }

  ctx.font = "600 11px ui-monospace, monospace";
  ctx.textBaseline = "middle";
  for (const o of overlay.orders ?? []) {
    const held = o.action_type === "hold";
    const path = held ? (o.path ?? []).slice(0, 1) : (o.path ?? []);
    if (path.length > 1) {
      ctx.beginPath();
      path.forEach(([r, c], i) => (i ? ctx.lineTo(px(c), py(r)) : ctx.moveTo(px(c), py(r))));
      ctx.strokeStyle = "#10151b";
      ctx.lineWidth = 4;
      ctx.stroke();
      ctx.strokeStyle = "#e8ecef";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    if (held && !path.length) continue;
    const tx = px(o.target[1]);
    const ty = py(o.target[0]);
    ctx.strokeStyle = "#e8ecef";
    ctx.lineWidth = 2;
    if (!held) ctx.strokeRect(tx - 5, ty - 5, 10, 10);

    const [ur, uc] = path.length > 1 ? along(path, progress) : held ? path[0] : o.target;
    ctx.beginPath();
    ctx.arc(px(uc), py(ur), 6, 0, Math.PI * 2);
    ctx.fillStyle = held ? "#f5b700" : o.action_type === "firebreak" ? "#00c2d1" : "#3fd2c7";
    ctx.fill();
    ctx.strokeStyle = "#10151b";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    const right = px(uc) < GRID * CELL - 34;
    ctx.textAlign = right ? "left" : "right";
    const lx = px(uc) + (right ? 10 : -10);
    ctx.lineWidth = 3;
    ctx.strokeText(o.unit_id, lx, py(ur));
    ctx.fillStyle = "#ffffff";
    ctx.fillText(o.unit_id, lx, py(ur));
  }

  for (const rep of overlay.reports ?? []) {
    const idx = Number(rep.cell_id.slice(1));
    const x = px(idx % GRID);
    const y = py(Math.floor(idx / GRID));
    ctx.beginPath();
    ctx.moveTo(x, y - 8);
    ctx.lineTo(x + 8, y);
    ctx.lineTo(x, y + 8);
    ctx.lineTo(x - 8, y);
    ctx.closePath();
    ctx.fillStyle = rep.state === "burning" ? "#ff4d1c" : "#35c772";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

export async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!(r.headers.get("content-type") ?? "").includes("application/json")) {
    throw new Error("The Prometheus API did not answer. Start it with: python prometheus.py start");
  }
  const body = await r.json();
  if (!r.ok) throw new Error(String(body.detail ?? `Request failed (${r.status})`));
  return body as T;
}

/** Live API first, then the run recorded for static hosting. */
export async function getJsonOrRecorded<T>(
  url: string,
  recorded: string
): Promise<{ data: T; isRecorded: boolean }> {
  try {
    return { data: await getJson<T>(url), isRecorded: false };
  } catch (e) {
    try {
      return { data: await getJson<T>(recorded), isRecorded: true };
    } catch {
      throw e;
    }
  }
}
