import { defineConfig } from "vitest/config";

// `base: "./"`: the site is served from `<site>/<version>/editor/` (mike's
// versioned docs), so every asset URL is relative.
export default defineConfig({
  base: "./",
  oxc: {
    jsx: { runtime: "automatic", importSource: "preact" },
  },
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 2000,
  },
  test: {
    include: ["test/**/*.test.ts", "test/**/*.test.tsx"],
    testTimeout: 60000,
  },
});
