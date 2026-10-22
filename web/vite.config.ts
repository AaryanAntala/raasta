import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs separately (raasta api serve, port 8000); in the container both share one origin.
declare const process: { env: Record<string, string | undefined> }; // Node, which runs this file
const api = process.env.RAASTA_API ?? "http://127.0.0.1:8000"; // override to point the dev server at another API
const proxied = ["/corridors", "/health", "/eval", "/audit-log", "/reset-demo", "/uploads", "/bridge/analyse", "/bridge/config", "/verify", "/monitor", "/tunnel"];

export default defineConfig({
  plugins: [react()],
  server: { proxy: Object.fromEntries(proxied.map((p) => [p, { target: api, changeOrigin: false }])) },
  build: { outDir: "dist", sourcemap: false },
  worker: { format: "es" }, // MapLibre starts its worker as a module worker
});
