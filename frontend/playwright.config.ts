// End-to-end checks of the built UI against the mock backend (?mock=1): no Python, no webview.
import {defineConfig, devices} from '@playwright/test';

const PORT = 5199;   // the vite port of this project (reused locally when one runs)

export default defineConfig({
  testDir: './e2e',
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: {baseURL: `http://localhost:${PORT}`, trace: 'retain-on-failure'},
  webServer: {
    // build first: preview serves src/setup_ready/web, which may be older than the sources
    command: `npm run build && npx vite preview --port ${PORT} --strictPort`,
    url: `http://localhost:${PORT}/index.html`,
    reuseExistingServer: !process.env.CI,
  },
  projects: [{name: 'chromium', use: {...devices['Desktop Chrome'], viewport: {width: 1280, height: 840}}}],
});
