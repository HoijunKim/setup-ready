// What the UI does with a reply from Python: show a plan to confirm, copy, open, or report.
import {call} from './bridge';
import {t} from './i18n';
import {notice, setStore} from './store';
import type {ActionReply} from './types';

export function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export async function copyText(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    // WebKitGTK and older WebView2 builds can refuse the async clipboard; fall back.
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    document.execCommand('copy');
    area.remove();
  }
}

export async function handle(reply: ActionReply | null | undefined): Promise<void> {
  if (!reply) return;
  if (reply.plan) {
    setStore({plan: reply.plan});
  } else if (reply.copy !== undefined) {
    await copyText(reply.copy);
    notice(reply.message || t('remedy.copied'), 'success');
  } else if (reply.message) {
    notice(reply.message);
  }
}

// Call a Python method whose reply may need the UI (plan / copy / open); report failures.
export async function act(method: string, ...args: unknown[]): Promise<void> {
  try {
    await handle(await call<ActionReply>(method, ...args));
  } catch (e) {
    notice(errText(e), 'error');
  }
}

// Fire-and-forget call; failures become an error notice.
export async function run<T = unknown>(method: string, ...args: unknown[]): Promise<T | undefined> {
  try {
    return await call<T>(method, ...args);
  } catch (e) {
    notice(errText(e), 'error');
    return undefined;
  }
}
