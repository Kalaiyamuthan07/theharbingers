import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backend = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": backend,
      "/mission": backend,
      "/reports": backend,
      "/scenarios": backend,
      "/simulate": backend,
      "/compare": backend,
      "/models": backend,
      "/explain": backend,
      "/data": backend,
      "/whatif": backend,
      "/pareto": backend,
      "/predict": backend,
      "/evaluate": backend,
      "/robustness": backend,
      "/blackout": backend
    }
  }
});
