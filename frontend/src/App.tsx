import {useEffect, useMemo, useState} from 'react';
import {AppShell} from '@astryxdesign/core/AppShell';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {CommandPalette, CommandPaletteFooter, CommandPaletteInput} from '@astryxdesign/core/CommandPalette';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Heading} from '@astryxdesign/core/Heading';
import {Icon} from '@astryxdesign/core/Icon';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Kbd} from '@astryxdesign/core/Kbd';
import {Layout, LayoutContent, LayoutHeader} from '@astryxdesign/core/Layout';
import {MoreMenu} from '@astryxdesign/core/MoreMenu';
import {NavIcon} from '@astryxdesign/core/NavIcon';
import {Selector} from '@astryxdesign/core/Selector';
import {SideNav, SideNavHeading, SideNavItem, SideNavSection} from '@astryxdesign/core/SideNav';
import {Spinner} from '@astryxdesign/core/Spinner';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {Text} from '@astryxdesign/core/Text';
import {Theme} from '@astryxdesign/core/theme';
import {useToast} from '@astryxdesign/core/Toast';
import {Toolbar} from '@astryxdesign/core/Toolbar';
import {Tooltip} from '@astryxdesign/core/Tooltip';
import {createStaticSource} from '@astryxdesign/core/Typeahead';
import {
  ArrowPathIcon,
  CommandLineIcon,
  CubeIcon,
  MagnifyingGlassIcon,
  ServerStackIcon,
  Squares2X2Icon,
} from '@heroicons/react/24/outline';
import {Activity as ActivityIcon} from 'lucide-react';
import {act, errText, run} from './actions';
import {call, onEvent} from './bridge';
import {useT} from './i18n';
import {Activity} from './pages/Activity';
import {Dashboard} from './pages/Dashboard';
import {Environments} from './pages/Environments';
import {Packages} from './pages/Packages';
import {dropNotice, setStore, useStore, type Page} from './store';
import {defaultThemeSlug, themes} from './astryx-themes';
import type {EnvsState, JobInfo, PackagesState, SessionState} from './types';
import {PlanDialog} from './ui';

const PAGES: {id: Page; key: string; icon: typeof CubeIcon}[] = [
  {id: 'dashboard', key: 'web.nav.dashboard', icon: Squares2X2Icon},
  {id: 'packages', key: 'pkg.title', icon: CubeIcon},
  {id: 'environments', key: 'pkg.envs', icon: ServerStackIcon},
  {id: 'activity', key: 'web.nav.activity', icon: CommandLineIcon},
];

// Jobs the user does not need a toast for: background listings and searches.
const QUIET = /^(scan|pkg:(list|search|show|outdated)|envs\.list)$/;

async function boot(): Promise<void> {
  try {
    const r = await call<{state: SessionState; strings: Record<string, string>; packages: PackagesState | null; envs: EnvsState | null}>('init');
    // An event that arrived while the reply was on its way (the first scan starting) is newer.
    setStore(s => ({state: s.state ?? r.state, strings: Object.keys(s.strings).length ? s.strings : r.strings,
      packages: s.packages ?? r.packages, envs: s.envs ?? r.envs, ready: true}));
  } catch (e) {
    setStore({fatal: errText(e)});
  }
}

export default function App() {
  const ready = useStore(s => s.ready);
  const fatal = useStore(s => s.fatal);
  const theme = useStore(s => s.state?.theme ?? 'auto');
  const lang = useStore(s => s.state?.lang ?? 'en');

  useEffect(() => {
    void boot();
  }, []);
  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  return (
    <Theme theme={themes[defaultThemeSlug]} mode={theme === 'auto' ? 'system' : theme}>
      {fatal ? (
        <EmptyState title="setup-ready" description={fatal} />
      ) : ready ? (
        <Shell />
      ) : (
        <VStack height="100dvh" hAlign="center" vAlign="center">
          <Spinner size="lg" />
        </VStack>
      )}
    </Theme>
  );
}

function Shell() {
  const t = useT();
  const page = useStore(s => s.page);
  const state = useStore(s => s.state)!;
  const notices = useStore(s => s.notices);
  const showToast = useToast();
  const [isPaletteOpen, setPaletteOpen] = useState(false);
  const [isDragging, setDragging] = useState(false);

  // Notices raised anywhere become toasts.
  useEffect(() => {
    for (const n of notices) {
      showToast({body: n.text, type: n.tone === 'error' ? 'error' : 'info'});
      dropNotice(n.id);
    }
  }, [notices, showToast]);

  // A finished job the user started gets a toast; failures always do.
  useEffect(
    () =>
      onEvent(e => {
        if (e.event !== 'job.done') return;
        const job = e.data as JobInfo;
        if (job.state === 'done' && QUIET.test(job.kind)) return;
        if (job.state === 'done') showToast({body: t('web.job_done', {title: job.title}), type: 'info'});
        else if (job.state === 'cancelled') showToast({body: t('web.job_cancelled', {title: job.title}), type: 'info'});
        else
          showToast({
            body: t('web.job_failed', {title: job.title}),
            type: 'error',
            endContent: <Button label={t('web.show_log')} size="sm" variant="ghost"
              onClick={() => setStore({page: 'activity', activityJob: job.id})} />,
          });
      }),
    [showToast, t],
  );

  // Keyboard: Ctrl+K palette, F5 / Ctrl+R re-scan (never reload the page), Ctrl+1..4 pages.
  // Nothing happens behind a dialog (a plan waiting for its confirmation) but closing the palette.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const mod = e.ctrlKey || e.metaKey;
      const key = e.key.toLowerCase();
      const rescan = e.key === 'F5' || (mod && key === 'r');
      if (rescan) e.preventDefault();
      if (document.querySelector('dialog[open]') && !(isPaletteOpen && mod && key === 'k')) return;
      if (mod && key === 'k') {
        e.preventDefault();
        setPaletteOpen(o => !o);
      } else if (rescan) {
        void run('rescan');
      } else if (mod && e.key >= '1' && e.key <= '4') {
        e.preventDefault();
        setStore({page: PAGES[Number(e.key) - 1].id});
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isPaletteOpen]);

  // Dropping a folder or requirements file checks it; Python reads the real path from the drop.
  useEffect(() => {
    const hasFiles = (e: DragEvent) => !!e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files');
    const over = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setDragging(true);
    };
    const leave = (e: DragEvent) => {
      if (!e.relatedTarget) setDragging(false);
    };
    const drop = (e: DragEvent) => {
      e.preventDefault();
      setDragging(false);
    };
    window.addEventListener('dragover', over);
    window.addEventListener('dragleave', leave);
    window.addEventListener('drop', drop);
    return () => {
      window.removeEventListener('dragover', over);
      window.removeEventListener('dragleave', leave);
      window.removeEventListener('drop', drop);
    };
  }, []);

  const content = {
    dashboard: <Dashboard />,
    packages: <Packages />,
    environments: <Environments />,
    activity: <Activity />,
  }[page];

  return (
    <AppShell
      contentPadding={0}
      sideNav={
        <SideNav
          collapsible
          header={
            <SideNavHeading
              heading="setup-ready"
              subheading={`v${state.version}`}
              icon={<NavIcon icon={<Icon icon={ActivityIcon} size="sm" />} />}
            />
          }
          footer={
            <SideNavSection title={t('web.palette')} isHeaderHidden>
              <SideNavItem
                label={t('web.palette')}
                icon={MagnifyingGlassIcon}
                endContent={<Kbd keys="Ctrl+K" />}
                onClick={() => setPaletteOpen(true)}
              />
            </SideNavSection>
          }>
          <SideNavSection title={t('web.nav.title')} isHeaderHidden>
            {PAGES.map(p => (
              <SideNavItem
                key={p.id}
                label={t(p.key)}
                icon={p.icon}
                isSelected={page === p.id}
                onClick={() => setStore({page: p.id})}
                endContent={p.id === 'activity' && state.busy ? <Spinner size="sm" /> : undefined}
              />
            ))}
          </SideNavSection>
        </SideNav>
      }>
      <Layout
        height="fill"
        header={
          <LayoutHeader hasDivider>
            <TopBar title={t(PAGES.find(p => p.id === page)!.key)} />
          </LayoutHeader>
        }
        content={
          <LayoutContent padding={6} label={t(PAGES.find(p => p.id === page)!.key)}>
            <VStack gap={5}>
              {isDragging && <Banner status="info" title={t('web.drop_hint')} />}
              {content}
            </VStack>
          </LayoutContent>
        }
      />
      <PlanDialog />
      <Palette isOpen={isPaletteOpen} onOpenChange={setPaletteOpen} />
    </AppShell>
  );
}

const ADD_PYTHON = '__add_python__';

function TopBar({title}: {title: string}) {
  const t = useT();
  const state = useStore(s => s.state)!;
  const job = state.job;
  const current = state.python || state.targets[0]?.python || '';
  const options = useMemo(
    () => [
      ...state.targets.map(tg => ({value: tg.python, label: tg.name, description: tg.python})),
      {type: 'divider' as const},
      {value: ADD_PYTHON, label: t('web.add_python')},
    ],
    [state.targets, t],
  );

  return (
    <Toolbar
      label={title}
      startContent={<Heading level={1}>{title}</Heading>}
      endContent={
        <HStack gap={2} vAlign="center">
          {job && (
            <HStack gap={2} vAlign="center">
              <Spinner size="sm" />
              {/* bounded so the bar stays one row in a 960px window; the whole title on hover */}
              <Tooltip content={job.title} placement="below">
                <HStack maxWidth={120}>
                  <Text type="supporting" maxLines={1}>{job.title}</Text>
                </HStack>
              </Tooltip>
              {job.kind !== 'scan' && (
                <Button label={t('web.stop')} size="sm" variant="ghost" clickAction={() => run('cancel', job.id)} />
              )}
            </HStack>
          )}
          <Selector
            label={t('web.target')}
            isLabelHidden
            width={220}
            options={options}
            value={current}
            onChange={v => {
              if (v === ADD_PYTHON) void act('add_python');
              else if (v && v !== current) void run('set_python', v);
            }}
          />
          <IconButton
            label={t('action.rescan')}
            tooltip={`${t('action.rescan')} (F5)`}
            icon={<Icon icon={ArrowPathIcon} />}
            variant="ghost"
            isDisabled={state.scan.state === 'scanning'}
            clickAction={() => run('rescan')}
          />
          <SettingsMenu />
        </HStack>
      }
    />
  );
}

function SettingsMenu() {
  const t = useT();
  const state = useStore(s => s.state)!;
  const mark = (on: boolean) => (on ? '✓ ' : '');
  return (
    <MoreMenu
      label={t('web.settings')}
      alignment="end"
      items={[
        {type: 'section', title: t('web.language'), items: [
          {label: `${mark(state.lang === 'ko')}${t('lang.ko')}`, onClick: () => void run('set_lang', 'ko')},
          {label: `${mark(state.lang === 'en')}${t('lang.en')}`, onClick: () => void run('set_lang', 'en')},
        ]},
        {type: 'section', title: t('web.theme'), items: (['auto', 'light', 'dark'] as const).map(m => ({
          label: `${mark(state.theme === m)}${t(`theme.${m}`)}`,
          onClick: () => void run('set_theme', m),
        }))},
        {type: 'divider'},
        {label: `${mark(state.probe)}${t('action.probe')}`, description: t('web.probe_tip'),
          onClick: () => void run('set_probe', !state.probe)},
        {label: t('action.export'), isDisabled: !state.report, onClick: () => void act('export_report')},
        {label: t('action.about'), onClick: () => void act('about')},
      ]}
    />
  );
}

type Command = {id: string; label: string; run: () => void};

function Palette({isOpen, onOpenChange}: {isOpen: boolean; onOpenChange: (open: boolean) => void}) {
  const t = useT();
  const state = useStore(s => s.state)!;
  const commands = useMemo<Command[]>(() => {
    const go = (page: Page) => () => setStore({page});
    return [
      ...PAGES.map(p => ({id: `go:${p.id}`, label: `${t('web.go')}: ${t(p.key)}`, run: go(p.id)})),
      {id: 'rescan', label: t('action.rescan'), run: () => void run('rescan')},
      {id: 'fixall', label: t('web.fixall'), run: () => void act('plan_fix_all')},
      {id: 'project', label: t('web.choose_project'), run: () => void act('pick_project')},
      ...state.profiles
        .filter(p => p.kind !== 'project')
        .map(p => ({id: `profile:${p.id}`, label: `${t('web.check')}: ${p.label}`,
          run: () => void run('set_profile', p.id)})),
      {id: 'lang', label: state.lang === 'ko' ? 'English' : '한국어',
        run: () => void run('set_lang', state.lang === 'ko' ? 'en' : 'ko')},
      ...(['auto', 'light', 'dark'] as const).map(m => ({id: `theme:${m}`,
        label: `${t('web.theme')}: ${t(`theme.${m}`)}`, run: () => void run('set_theme', m)})),
      {id: 'export', label: t('action.export'), run: () => void act('export_report')},
      {id: 'tests', label: t('test.runall'), run: () => void act('run_tests', null)},
    ];
  }, [state.profiles, state.lang, t]);
  const source = useMemo(() => createStaticSource(commands), [commands]);

  // Type, then Enter runs the top match: the palette clears its highlight on every keystroke, so
  // without an arrow key Enter would do nothing. Not while an IME (Hangul) is still composing:
  // WebKit sends the committing Enter after compositionend, marked only by keyCode 229.
  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      const input = e.target as HTMLElement;
      if (e.key !== 'Enter' || e.isComposing || e.keyCode === 229 || input.getAttribute('aria-activedescendant')) return;
      const list = document.getElementById(input.getAttribute('aria-controls') ?? '');
      const first = list?.querySelector<HTMLElement>('[role="option"]:not([aria-disabled="true"])');
      if (first) {
        e.preventDefault();
        first.click();
      }
    };
    document.addEventListener('keydown', onKey, true);
    return () => document.removeEventListener('keydown', onKey, true);
  }, [isOpen]);

  return (
    <CommandPalette
      isOpen={isOpen}
      onOpenChange={onOpenChange}
      searchSource={source}
      label={t('web.palette')}
      input={<CommandPaletteInput placeholder={t('web.palette_search')} label={t('web.palette')} />}
      footer={
        <CommandPaletteFooter>
          <HStack gap={4}>
            {([['up', null], ['down', 'web.kbd_move'], ['enter', 'web.kbd_run'], ['escape', 'web.kbd_close']] as const)
              .map(([keys, key]) => (
                <HStack key={keys} gap={1} vAlign="center">
                  <Kbd keys={keys} />
                  {key && <Text size="sm" color="secondary">{t(key)}</Text>}
                </HStack>
              ))}
          </HStack>
        </CommandPaletteFooter>
      }
      emptySearchText={t('web.palette_empty')}
      onValueChange={id => {
        onOpenChange(false);
        commands.find(c => c.id === id)?.run();
      }}
    />
  );
}
