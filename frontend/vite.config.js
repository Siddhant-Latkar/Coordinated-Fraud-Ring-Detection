import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development (`npm run dev`) the UI runs on :5173 and forwards API calls
// to the FastAPI server on :8000. In production the built files in dist/ are
// served by FastAPI itself, so no proxy or CORS setup is needed.
const API = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": API,
      "/transactions": API,
      "/health": API,
    },
  },
});
