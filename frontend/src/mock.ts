// A stand-in backend for `npm run dev` and the end-to-end tests (`?mock=1`). It replays a real
// session snapshot (frontend/src/mock-fixture.json, generated from core_session.Session) and
// simulates jobs, so the UI can be built and tested without Python.
import fixture from './mock-fixture.json';
import type {Api} from './bridge';
import type {AppEvent, JobInfo, Plan, SessionState} from './types';

type Lang = 'en' | 'ko';

export function createMock(dispatch: (batch: AppEvent[]) => void): Api {
  const params = new URLSearchParams(location.search);
  let lang: Lang = (params.get('lang') as Lang) || 'ko';
  let state: SessionState = structuredClone(
    (fixture.state as unknown as Record<Lang, SessionState>)[lang],
  );
  let jobId = 100;
  const plans = new Map<string, Plan>();
  let planId = 0;

  const emit = (event: string, data: unknown) => dispatch([{event, data}]);
  const fx = (key: 'packages' | 'envs') => structuredClone((fixture as any)[key][lang]);
  const strings = () => (fixture.strings as Record<Lang, Record<string, string>>)[lang];
  const push = () => emit('state', state);

  function runJob(title: string, lines: string[], after?: () => void, kind = 'mock'): JobInfo {
    const job: JobInfo = {
      id: ++jobId, kind, title, exclusive: true, state: 'running', rc: null,
      error: '', started: Date.now() / 1000, ended: null,
    };
    state = {...state, busy: true, job};
    emit('job.start', job);
    push();
    lines.forEach((text, i) =>
      window.setTimeout(() => emit('job.line', {id: job.id, text}), 120 * (i + 1)),
    );
    window.setTimeout(() => {
      const done = {...job, state: 'done' as const, rc: 0, ended: Date.now() / 1000};
      after?.();
      state = {...state, busy: false, job: null};
      emit('job.done', done);
      push();
    }, 120 * (lines.length + 2));
    return job;
  }

  function plan(p: Omit<Plan, 'id'>): {plan: Plan} {
    const full = {...p, id: `m${++planId}`};
    plans.set(full.id, full);
    return {plan: full};
  }

  const methods: Record<string, (...args: any[]) => unknown> = {
    init: () => ({state, strings: strings(), packages: fx('packages'), envs: fx('envs')}),
    rescan: () => {
      state = {...state, scan: {...state.scan, state: 'scanning'}};
      return {job: runJob(strings()['status.scanning'] ?? 'scanning', ['probe'], () => {
        state = {...state, scan: {state: 'idle', failed: '', last: Date.now() / 1000}};
      })};
    },
    set_lang: (l: Lang) => {
      lang = l;
      state = {
        ...structuredClone((fixture.state as unknown as Record<Lang, SessionState>)[lang]),
        lang,
      };
      emit('strings', strings());
      push();
    },
    set_theme: (theme: SessionState['theme']) => {
      state = {...state, theme};
      push();
    },
    set_python: (python: string) => {
      state = {...state, python};
      push();
    },
    set_profile: (profile: string) => {
      state = {...state, profile};
      push();
    },
    set_probe: (probe: boolean) => {
      state = {...state, probe};
      push();
    },
    act: (check: string, remedyId: string) => {
      const rows = state.report?.categories.flatMap(c => c.rows) ?? [];
      const rem = rows.find(r => r.name === check)?.remedies.find(r => r.id === remedyId)
        ?? state.report?.presets.flatMap(p => p.remedies).find(r => r.id === remedyId);
      if (!rem) throw new Error('gone');
      return plan({title: rem.label, steps: [{label: rem.label, cmd: rem.cmd}],
        confirm: rem.danger ? 'yesno' : 'none', confirm_word: '', danger: rem.danger,
        note: rem.note, warnings: [], choices: []});
    },
    plan_preset: (id: string) => plan({title: `${id}`, steps: [
        {label: 'PyTorch', cmd: 'python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128'},
      ], confirm: 'yesno', confirm_word: '', danger: false, note: '', warnings: [], choices: []}),
    plan_fix_all: () => plan({title: strings()['action.fixall'] ?? 'Fix all',
      steps: [
        {label: 'PyTorch', cmd: 'python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128'},
        {label: 'numpy', cmd: 'python -m pip install --upgrade "numpy>=2"'},
      ],
      confirm: 'yesno', confirm_word: '', danger: false, note: '', warnings: [], choices: []}),
    run_plan: (id: string) => {
      const p = plans.get(id);
      plans.delete(id);
      if (!p) throw new Error('expired');
      return {job: runJob(p.title, p.steps.flatMap(s => [`$ ${s.cmd}`, 'Collecting...',
        'Successfully installed']))};
    },
    run_tests: () => ({job: runJob('CPU', ['SRTEST:OK|cpu 1.2 GFLOPS'], () => {
      state = {...state, tests: state.tests.map(t => ({...t, result: {ok: true, detail: '1.2 GFLOPS'}}))};
    })}),
    cancel: () => true,
    export_report: () => 'saved',
    pick_project: () => null,
    add_python: () => null,
    open_external: () => null,
    refresh_targets: () => push(),
    job_log: () => [],
  };

  // Packages / environments calls: changes come back as a plan, the rest run as a short job.
  function generic(method: string) {
    return (...args: unknown[]) => {
      const cmd = `${method}(${args.map(a => JSON.stringify(a)).join(', ')})`;
      if (/install|upgrade|uninstall|purge|plan_/.test(method)) {
        return plan({title: method, steps: [{label: method, cmd}], confirm: method.includes('delete') ? 'type' : 'none',
          confirm_word: 'env', danger: /uninstall|delete|purge/.test(method), note: '', warnings: [], choices: []});
      }
      if (method.startsWith('pick_')) return null;
      return {job: runJob(method, [`$ ${cmd}`, 'ok'], undefined, /refresh|outdated|details|search/.test(method) ? 'pkg:list' : 'mock')};
    };
  }

  return {
    async call(method, args, _kwargs) {
      const fn = methods[method] ?? generic(method);
      try {
        return {ok: true, result: await fn(...args)};
      } catch (e) {
        return {ok: false, error: e instanceof Error ? e.message : String(e)};
      }
    },
  };
}
