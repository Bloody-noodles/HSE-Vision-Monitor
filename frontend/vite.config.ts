import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
export default defineConfig({
  plugins: [react()],
  // This workspace uses ordinary local node_modules directories. Preserving
  // those paths avoids Vite's Windows realpath probe spawning `net use`.
  resolve: { preserveSymlinks: true },
  server: { host: '127.0.0.1', port: 5173 },
  test: { environment: 'jsdom', restoreMocks: true, include: ['tests/**/*.test.tsx'] },
});
