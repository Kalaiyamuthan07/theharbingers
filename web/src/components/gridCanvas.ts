export interface UnitPos {
  id: string;
  type: string;
  r: number;
  c: number;
}

export const STRATEGY_LABEL: Record<string, string> = {
  B0: "No Action (B0)",
  B2: "Nearest Front (B2)",
  O1: "Risk-Weighted (O1)",
  O2: "Look-Ahead (O2)",
  O3: "Look-Ahead + Firebreaks (O3)",
  O4: "Spread-Cutting (O4)",
};

export function drawGrid(
  canvas: HTMLCanvasElement | null,
  grid: number[][],
  elev?: number[][],
  mode: "state" | "prob" | "unc" = "state",
  units?: UnitPos[],
  overlayCells?: [number, number][]
) {
  if (!canvas || !grid.length) return;
  const h = grid.length;
  const w = grid[0].length;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const s = 11;
  canvas.width = w * s;
  canvas.height = h * s;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (mode === "prob") {
        const p = Math.max(0, Math.min(1, grid[r][c]));
        const red = Math.round(23 + (255 - 23) * p);
        const green = Math.round(29 + (77 - 29) * p);
        const blue = Math.round(36 + (28 - 36) * p);
        ctx.fillStyle = `rgb(${red},${green},${blue})`;
      } else if (mode === "unc") {
        const p = Math.max(0, Math.min(1, grid[r][c] * 3.0));
        const red = Math.round(23 + (245 - 23) * p);
        const green = Math.round(29 + (183 - 29) * p);
        const blue = Math.round(36 + (0 - 36) * p);
        ctx.fillStyle = `rgb(${red},${green},${blue})`;
      } else {
        const st = grid[r][c];
        const shade = elev
          ? Math.max(0, Math.min(26, Math.round(((elev[r][c] - 1600) / 700) * 26)))
          : 0;
        if (st === 1) ctx.fillStyle = "#ff4d1c";
        else if (st === 2) ctx.fillStyle = "#4a4a4a";
        else if (st === 3) ctx.fillStyle = "#3fd2c7";
        else if (st === 4) ctx.fillStyle = "#00c2d1";
        else ctx.fillStyle = `rgb(${38 + shade},${50 + shade},${38 + shade})`;
      }
      ctx.fillRect(c * s, (h - 1 - r) * s, s, s); // row 0 is the southern edge
    }
  }

  if (overlayCells && overlayCells.length > 0) {
    ctx.strokeStyle = "#00c2d1";
    ctx.lineWidth = 1.5;
    for (const [rr, cc] of overlayCells) {
      const dr = Math.floor(rr / 2);
      const dc = Math.floor(cc / 2);
      ctx.strokeRect(dc * s + 1, (h - 1 - dr) * s + 1, s - 2, s - 2);
    }
  }

  if (units && units.length > 0) {
    for (const u of units) {
      const x = u.c * s + s * 0.5;
      const y = (h - 1 - u.r) * s + s * 0.5;
      ctx.beginPath();
      if (u.type === "bulldozer") {
        ctx.fillStyle = "#f5b700";
        ctx.fillRect(x - 5, y - 5, 10, 10);
        ctx.strokeStyle = "#10151b";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x - 5, y - 5, 10, 10);
      } else if (u.type === "helicopter") {
        ctx.moveTo(x, y - 6);
        ctx.lineTo(x + 6, y + 5);
        ctx.lineTo(x - 6, y + 5);
        ctx.closePath();
        ctx.fillStyle = "#5aa9ff";
        ctx.fill();
        ctx.strokeStyle = "#10151b";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      } else {
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fillStyle = "#3fd2c7";
        ctx.fill();
        ctx.strokeStyle = u.type === "engine" ? "#e8ecef" : "#10151b";
        ctx.lineWidth = u.type === "engine" ? 2.2 : 1.4;
        ctx.stroke();
      }
    }
  }
}

export function tierPillClass(tier: string): string {
  if (tier === "Extreme") return "pill pill-danger";
  if (tier === "High") return "pill pill-warn";
  if (tier === "Moderate") return "pill pill-neutral";
  return "pill pill-ok";
}

export function gaugeColor(prob: number): string {
  if (prob >= 0.78) return "#ff3b3b";
  if (prob >= 0.55) return "#ff7a1a";
  if (prob >= 0.30) return "#f5b700";
  return "#35c772";
}
