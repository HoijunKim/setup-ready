// JS <-> Python bridge. Calls go to `window.pywebview.api.call(method, args)`; Python pushes
// batches of events into `window.__srEvents`. A mock backend stands in only in development
// (`npm run dev`) or with `?mock=1` (end-to-end tests), never silently in the real app.
import type {AppEvent} from './types';

type Reply = {ok: true; result: unknown} | {ok: false; error: string};
export type Api = {
  call(method: string, args: unknown[], kwargs: Record<string, unknown>, key: string): Promise<Reply>;
};

// Keyword arguments for a Python method: call('envs.plan_import', path, kw({prune: true})).
class Kw {
  values: Record<string, unknown>;
  constructor(values: Record<string, unknown>) {
    this.values = values;
  }
}
export const kw = (values: Record<string, unknown>) => new Kw(values);

declare global {
  interface Window {
    pywebview?: {api: Api};
    __srEvents?: (batch: AppEvent[]) => void;
  }
}

export class ApiError extends Error {}

const listeners = new Set<(e: AppEvent) => void>();

export function onEvent(fn: (e: AppEvent) => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

export function dispatch(batch: AppEvent[]): void {
  for (const e of batch) {
    for (const fn of listeners) fn(e);
  }
}

window.__srEvents = dispatch;

const mockAllowed = import.meta.env.DEV || new URLSearchParams(location.search).has('mock');
// Python hands the bridge to whatever page the window shows; only this page's URL carries the
// per-launch key that every call must present.
const key = new URLSearchParams(location.hash.slice(1)).get('k') ?? '';

let apiPromise: Promise<Api> | null = null;

function api(): Promise<Api> {
  if (!apiPromise) {
    apiPromise = new Promise<Api>((resolve, reject) => {
      // pywebview creates `api` first and attaches its functions later (pywebviewready): an
      // `api` without `call` yet is not ready.
      const ready = () => typeof window.pywebview?.api?.call === 'function';
      if (ready()) {
        resolve(window.pywebview!.api);
        return;
      }
      window.addEventListener('pywebviewready', () => resolve(window.pywebview!.api), {once: true});
      // The webview can take a few seconds to inject the API on a cold start. Only a dev server
      // or an end-to-end run (?mock=1) falls back to the mock, and quickly; the app waits.
      window.setTimeout(async () => {
        if (ready()) return;
        if (mockAllowed) {
          const {createMock} = await import('./mock');
          resolve(createMock(dispatch));
        } else {
          reject(new ApiError('The setup-ready backend did not start.'));
        }
      }, mockAllowed ? 800 : 30000);
    });
  }
  return apiPromise;
}

export async function call<T = unknown>(method: string, ...args: unknown[]): Promise<T> {
  const last = args.at(-1);
  const kwargs = last instanceof Kw ? (args.pop() as Kw).values : {};
  while (args.length && args.at(-1) === undefined) args.pop();   // JSON has no undefined
  const reply = await (await api()).call(method, args, kwargs, key);
  if (!reply.ok) throw new ApiError(reply.error);
  return reply.result as T;
}
