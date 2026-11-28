import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// Dev server (npm run dev): HTTPS on 5173 using the shared /certs, proxying the API to the backend.
// Production: `npm run build` -> dist/, served by the FastAPI backend on https://<host>:8443.
const certs = resolve(dirname(fileURLToPath(import.meta.url)), '../certs');
const https = existsSync(resolve(certs, 'server.key'))
  ? { key: readFileSync(resolve(certs, 'server.key')), cert: readFileSync(resolve(certs, 'server.crt')) }
  : undefined;
const backend = process.env.AIRDROP_BACKEND ?? 'https://127.0.0.1:8443';

export default defineConfig({
  base: './',
  server: {
    host: true,
    port: 5173,
    https,
    proxy: {
      '/api': { target: backend, secure: false, changeOrigin: true },
      '/outputs': { target: backend, secure: false, changeOrigin: true },
      '/ws': { target: backend, secure: false, ws: true, changeOrigin: true },
    },
  },
  build: { target: 'es2020', chunkSizeWarningLimit: 2000 },
});
