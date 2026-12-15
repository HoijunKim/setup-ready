# setup-ready web UI

The desktop window's interface: React + [Astryx](https://www.npmjs.com/package/@astryxdesign/core),
built by Vite into `../src/setup_ready/web/`, which `setup_ready.gui_web` opens in the OS webview
(pywebview). The build is committed, so installing setup-ready never needs Node.

```sh
npm ci
npm run dev          # http://localhost:5199/ against a mock backend (no Python)
npm run build        # type-check, then write ../src/setup_ready/web/ (commit it)
npm run lint
npm run test:e2e     # Playwright against the built UI with ?mock=1
```

- Every call goes through `window.pywebview.api.call(method, args, kwargs)` (`src/bridge.ts`);
  Python allowlists the methods (`gui_web.py`) and pushes events to `window.__srEvents`.
- Strings come from the Python table (`setup_ready/i18n.py`), so the CLI, the terminal UI and
  this window say the same thing.
- The mock backend replays `src/mock-fixture.json`; regenerate it with
  `python scripts/web_fixture.py` after a backend change (it replaces personal paths and names).
- CI rebuilds the UI and fails when the committed build is stale.
