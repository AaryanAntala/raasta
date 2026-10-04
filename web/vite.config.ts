import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs separately (raasta api serve, port 8000); in the container both share one origin.
const api = "http://127.0.0.1:8000";
const proxied = ["/corridors", "/health", "/eval", "/audit-log", "/reset-demo"];

export default defineConfig({
  plugins: [react()],
  server: { proxy: Object.fromEntries(proxied.map((p) => [p, { target: api, changeOrigin: false }])) },
  build: { outDir: "dist", sourcemap: false },
  worker: { format: "es" }, // MapLibre starts its worker as a module worker
});
