import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: '.', timeout: 60000, workers: 1,
  use: { baseURL: 'http://127.0.0.1:4173', launchOptions: { args: ['--use-angle=swiftshader', '--mute-audio'] } },
  webServer: { command: 'node ../scripts/serve.mjs', url: 'http://127.0.0.1:4173', reuseExistingServer: true },
});
