import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The assistant's provider key stays on this machine: the client only ever calls
// /api/llm, and the dev/preview server adds the Authorization header. A
// production build served as static files has no proxy, so the assistant falls
// back to its offline draft there.
const proxy = (key: string) =>
  key
    ? {
        "/api/llm": {
          target: "https://api.groq.com/openai/v1",
          changeOrigin: true,
          rewrite: (path: string) => path.replace(/^\/api\/llm/, ""),
          headers: { Authorization: `Bearer ${key}` },
        },
      }
    : undefined;

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  const key = env.GROQ_API_KEY ?? "";

  return {
    plugins: [react(), tailwindcss()],
    server: { host: "127.0.0.1", port: 5173, proxy: proxy(key) },
    preview: { host: "127.0.0.1", port: 4173, proxy: proxy(key) },
  };
});
