// Python environments: one card each, a create wizard, clone / export / import, guarded delete.
import {useEffect, useState} from 'react';
import {Badge} from '@astryxdesign/core/Badge';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Grid} from '@astryxdesign/core/Grid';
import {Heading} from '@astryxdesign/core/Heading';
import {Layout, LayoutContent, LayoutFooter} from '@astryxdesign/core/Layout';
import {MoreMenu} from '@astryxdesign/core/MoreMenu';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {Selector} from '@astryxdesign/core/Selector';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {Spinner} from '@astryxdesign/core/Spinner';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {Switch} from '@astryxdesign/core/Switch';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {act, errText, handle, run} from '../actions';
import {call, kw} from '../bridge';
import {useT} from '../i18n';
import {notice, useStore} from '../store';
import type {ActionReply, EnvInfo, EnvsState} from '../types';

type Form = 'create' | 'import' | {clone: EnvInfo} | null;

export function Environments() {
  const t = useT();
  const envs = useStore(s => s.envs);
  const busy = useStore(s => s.state?.busy ?? false);
  const [form, setForm] = useState<Form>(null);

  useEffect(() => {
    void run('envs.refresh');
  }, []);

  if (!envs) return <Skeleton height={320} />;
  const created = envs.last.created ? envs.envs.find(e => e.python === envs.last.created) : undefined;

  return (
    <VStack gap={5}>
      <HStack hAlign="between" vAlign="center" gap={2} wrap="wrap">
        <HStack gap={2} vAlign="center">
          <Text type="supporting">
            {envs.conda.available ? t('web.conda_found', {flavor: envs.conda.flavor || 'conda'}) : t('pkg.no_conda')}
          </Text>
          {envs.loading && <Spinner size="sm" />}
        </HStack>
        <HStack gap={2}>
          <Button label={t('pkg.refresh')} variant="ghost" clickAction={() => run('envs.refresh')} />
          <Button label={t('pkg.import_env')} isDisabled={busy} onClick={() => setForm('import')} />
          <Button label={t('pkg.group_create')} variant="primary" isDisabled={busy} onClick={() => setForm('create')} />
        </HStack>
      </HStack>
      {created && !created.current && (
        <Banner status="success" title={t('web.env_created', {name: created.name})}
          endContent={<Button label={t('web.use_env')} size="sm" variant="primary"
            clickAction={() => run('set_python', created.python)} />} />
      )}
      {envs.envs.length ? (
        <Grid columns={{minWidth: 300, repeat: 'fill'}} gap={3}>
          {envs.envs.map(env => <EnvCard key={env.id} env={env} onClone={() => setForm({clone: env})} />)}
        </Grid>
      ) : (
        <EmptyState title={t('web.no_envs')} actions={
          <Button label={t('pkg.group_create')} variant="primary" onClick={() => setForm('create')} />} />
      )}
      {form === 'create' && <CreateDialog envs={envs} onClose={() => setForm(null)} />}
      {form === 'import' && <ImportDialog envs={envs} onClose={() => setForm(null)} />}
      {form && typeof form === 'object' && <CloneDialog source={form.clone} onClose={() => setForm(null)} />}
    </VStack>
  );
}

function EnvCard({env, onClone}: {env: EnvInfo; onClone: () => void}) {
  const t = useT();
  const busy = useStore(s => s.state?.busy ?? false);
  const conda = env.kind.startsWith('conda');
  const exportEnv = async () => {
    const path = await run<string | null>('pick_save', conda ? 'yaml' : 'requirements',
      conda ? `${env.name}.yml` : `${env.name}-requirements.txt`);
    if (!path) return;
    const r = await run<{warnings: string[]}>('envs.export', env.id, path);
    r?.warnings.forEach(w => notice(w));
  };
  const deletable = !env.current && !env.running && !env.is_base;

  return (
    <Card>
      <VStack gap={3}>
        <HStack hAlign="between" vAlign="start" gap={2}>
          <VStack gap={1}>
            <Heading level={3} maxLines={1}>{env.name || env.label}</Heading>
            <Text type="supporting">{env.label}</Text>
          </VStack>
          <HStack gap={1} wrap="wrap">
            {env.current && <Badge variant="success" label={t('web.env_target')} />}
            {env.running && <Badge variant="info" label={t('web.env_running')} />}
            {env.is_base && <Badge label="base" />}
            <Badge label={conda ? 'conda' : env.kind} />
          </HStack>
        </HStack>
        <Text type="code" size="sm" color="secondary" maxLines={2}>{env.prefix || env.python}</Text>
        <HStack gap={2} vAlign="center">
          {!env.current && (
            <Button label={t('web.use_env')} size="sm" variant="primary" isDisabled={busy}
              clickAction={() => run('set_python', env.python)} />
          )}
          <Button label={t('pkg.export_env')} size="sm" variant="ghost" isDisabled={busy} clickAction={exportEnv} />
          <Button label={t('pkg.clone_env')} size="sm" variant="ghost" isDisabled={busy} onClick={onClone} />
          <MoreMenu size="sm" label={t('web.more')} alignment="end" items={[
            {label: t('pkg.delete_env'), variant: 'destructive', isDisabled: !deletable || busy,
              description: deletable ? undefined : t('web.cannot_delete'),
              onClick: () => void act('envs.plan_delete', env.id)},
          ]} />
        </HStack>
      </VStack>
    </Card>
  );
}

// A refused form (a taken name, a folder that is not empty) stays open with what was typed and
// says why; an accepted one closes and shows the plan to confirm.
function FormDialog({title, onClose, onSubmit, canSubmit, children}: {
  title: string; onClose: () => void; onSubmit: () => Promise<ActionReply>; canSubmit: boolean;
  children: React.ReactNode;
}) {
  const t = useT();
  const [error, setError] = useState('');
  return (
    <Dialog isOpen onOpenChange={o => !o && onClose()} width={560} purpose="form">
      <Layout
        height="auto"
        header={<DialogHeader title={title} onOpenChange={o => !o && onClose()} />}
        content={
          <LayoutContent>
            <VStack gap={3}>
              {children}
              {error && <Banner status="error" title={error} />}
            </VStack>
          </LayoutContent>
        }
        footer={
          <LayoutFooter>
            <HStack gap={2} hAlign="end">
              <Button label={t('pkg.cancel')} variant="ghost" onClick={onClose} />
              <Button label={t('web.next')} variant="primary" isDisabled={!canSubmit}
                clickAction={async () => {
                  try {
                    const reply = await onSubmit();
                    onClose();
                    await handle(reply);
                  } catch (e) {
                    setError(errText(e));
                  }
                }} />
            </HStack>
          </LayoutFooter>
        }
      />
    </Dialog>
  );
}

function FolderField({label, value, onChange, placeholder}: {
  label: string; value: string; onChange: (v: string) => void; placeholder?: string;
}) {
  const t = useT();
  return (
    <HStack gap={2} vAlign="end">
      <TextInput label={label} value={value} onChange={onChange} placeholder={placeholder} width="100%" />
      <Button label={t('pkg.browse')} variant="ghost" clickAction={async () => {
        const p = await run<string | null>('pick_folder', value || null);
        if (p) onChange(p);
      }} />
    </HStack>
  );
}

function CreateDialog({envs, onClose}: {envs: EnvsState; onClose: () => void}) {
  const t = useT();
  const targets = useStore(s => s.state?.targets ?? []);
  const [kind, setKind] = useState<'venv' | 'conda'>('venv');
  const [name, setName] = useState('');
  const [dir, setDir] = useState('');
  const [base, setBase] = useState(targets[0]?.python ?? '');
  const [pyver, setPyver] = useState(envs.defaults.python_version);
  const [channels, setChannels] = useState(envs.defaults.channels);
  const [systemSite, setSystemSite] = useState(false);
  const [upgradeDeps, setUpgradeDeps] = useState(true);

  return (
    <FormDialog
      title={t('pkg.group_create')}
      onClose={onClose}
      canSubmit={name.trim().length > 0}
      onSubmit={() => kind === 'venv'
        ? call<ActionReply>('envs.plan_create_venv', name.trim(), dir.trim(), base, kw({system_site: systemSite, upgrade_deps: upgradeDeps}))
        : call<ActionReply>('envs.plan_create_conda', name.trim(), pyver.trim(), channels)}>
      <SegmentedControl label={t('web.env_kind')} value={kind} onChange={v => setKind(v as 'venv' | 'conda')} layout="fill">
        <SegmentedControlItem value="venv" label="venv" />
        <SegmentedControlItem value="conda" label="conda" isDisabled={!envs.conda.available} />
      </SegmentedControl>
      <TextInput label={t('pkg.env_name')} value={name} onChange={setName} hasAutoFocus isRequired placeholder="my-project" />
      {kind === 'venv' ? (
        <>
          <FolderField label={t('pkg.target_dir')} value={dir} onChange={setDir} placeholder={t('web.default_dir')} />
          <Selector label={t('pkg.base_python')} value={base} onChange={v => v && setBase(v)}
            options={targets.map(tg => ({value: tg.python, label: tg.name, description: tg.python}))} />
          <Switch label={t('pkg.upgrade_deps')} value={upgradeDeps} onChange={setUpgradeDeps} />
          <Switch label={t('pkg.system_site')} value={systemSite} onChange={setSystemSite} />
        </>
      ) : (
        <>
          <TextInput label={t('pkg.py_version')} value={pyver} onChange={setPyver} placeholder="3.12" />
          <TextInput label={t('pkg.channels')} value={channels} onChange={setChannels} />
        </>
      )}
    </FormDialog>
  );
}

function CloneDialog({source, onClose}: {source: EnvInfo; onClose: () => void}) {
  const t = useT();
  const conda = source.kind.startsWith('conda');
  const [name, setName] = useState(`${source.name || 'env'}-copy`);
  const [dir, setDir] = useState('');
  return (
    <FormDialog title={`${t('pkg.clone_env')}: ${source.name || source.label}`} onClose={onClose}
      canSubmit={name.trim().length > 0}
      onSubmit={() => call<ActionReply>('envs.plan_clone', source.id, name.trim(), dir.trim())}>
      <TextInput label={t('pkg.env_name')} value={name} onChange={setName} hasAutoFocus />
      {!conda && <FolderField label={t('pkg.target_dir')} value={dir} onChange={setDir} placeholder={t('web.default_dir')} />}
    </FormDialog>
  );
}

function ImportDialog({envs, onClose}: {envs: EnvsState; onClose: () => void}) {
  const t = useT();
  const [path, setPath] = useState('');
  const [name, setName] = useState('');
  const [dir, setDir] = useState('');
  const [into, setInto] = useState<string>('');
  const [prune, setPrune] = useState(false);
  const yaml = /\.ya?ml$/i.test(path);
  return (
    <FormDialog title={t('pkg.import_env')} onClose={onClose} canSubmit={path.trim().length > 0}
      onSubmit={() => call<ActionReply>('envs.plan_import', path.trim(), kw({name: name.trim(), target_dir: dir.trim(),
        into_id: into || null, prune}))}>
      <HStack gap={2} vAlign="end">
        <TextInput label={t('web.import_file')} value={path} onChange={setPath} width="100%"
          placeholder="environment.yml / requirements.txt" />
        <Button label={t('pkg.browse')} variant="ghost" clickAction={async () => {
          const p = await run<string | null>('pick_open', 'env');
          if (p) setPath(p);
        }} />
      </HStack>
      <Selector label={t('web.import_into')} value={into} onChange={v => setInto(v ?? '')}
        options={[{value: '', label: t('web.import_new')},
          ...envs.envs.filter(e => !e.is_base).map(e => ({value: e.id, label: e.name || e.label, description: e.prefix}))]} />
      {!into && (
        <>
          <TextInput label={t('pkg.env_name')} value={name} onChange={setName} />
          {!yaml && <FolderField label={t('pkg.target_dir')} value={dir} onChange={setDir} placeholder={t('web.default_dir')} />}
        </>
      )}
      {into && yaml && <Switch label={t('pkg.prune')} value={prune} onChange={setPrune} />}
    </FormDialog>
  );
}
