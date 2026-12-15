import {existsSync, readdirSync, readFileSync} from 'node:fs';
import {join} from 'node:path';
import {defineConfig, type Plugin} from 'vite';
import react from '@vitejs/plugin-react';

// MIT, ISC and OFL ask for their notice to travel with the code: write the license of every npm
// package that ends up in the bundle (plus the bundled font) next to it.
function thirdPartyLicenses(always: string[]): Plugin {
  const licenseText = (dir: string) => {
    for (const where of [dir, join(dir, 'dist')]) {
      const file = existsSync(where) && readdirSync(where).find(f => /^(licen[cs]e|copying)/i.test(f));
      if (file) return readFileSync(join(where, file), 'utf8').trim();
    }
    return '(the package ships no license file)';
  };
  return {
    name: 'third-party-licenses',
    apply: 'build',
    generateBundle() {
      const dirs = new Map(always.map(name => [name, join('node_modules', name)]));
      for (const id of this.getModuleIds()) {
        const path = id.replace(/\\/g, '/');
        const found = [...path.matchAll(/\/node_modules\/((?:@[^/]+\/)?[^/]+)\//g)].at(-1);   // innermost
        if (found) dirs.set(found[1], path.slice(0, found.index + found[0].length));
      }
      const parts = [...dirs.keys()].sort().map(name => {
        const dir = dirs.get(name)!;
        const pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'));
        return `${name} ${pkg.version} (${pkg.license})\n\n${licenseText(dir)}`;
      });
      this.emitFile({type: 'asset', fileName: 'THIRD_PARTY_LICENSES.txt',
        source: parts.join(`\n\n${'-'.repeat(72)}\n\n`) + '\n'});
    },
  };
}

// The build lands inside the Python package so the wheel, the frozen binaries and a git
// install all carry the UI without Node. Relative asset URLs work from the app's local server.
export default defineConfig({
  plugins: [react(), thirdPartyLicenses(['pretendard'])],
  base: './',
  build: {
    outDir: '../src/setup_ready/web',
    emptyOutDir: true,
    assetsDir: 'assets',
    chunkSizeWarningLimit: 2000,
    sourcemap: false,
  },
  server: {port: 5199, strictPort: true},
});
