// Shared pieces: status dots, the fix buttons of a row, and the dialog that confirms a plan.
import {useState} from 'react';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {CodeBlock} from '@astryxdesign/core/CodeBlock';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {Layout, LayoutContent, LayoutFooter} from '@astryxdesign/core/Layout';
import {MoreMenu} from '@astryxdesign/core/MoreMenu';
import {RadioList, RadioListItem} from '@astryxdesign/core/RadioList';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {act, errText, handle} from './actions';
import {call} from './bridge';
import {useT} from './i18n';
import {notice, setStore, useStore} from './store';
import type {ActionReply, Plan, RemedyView, Sev} from './types';

const DOT = {pass: 'success', warn: 'warning', fail: 'error', info: 'neutral'} as const;
const INSTANT = new Set(['OPEN_URL', 'OPEN_SETTINGS', 'COPY']);   // remedies.INSTANT_KINDS

export function SevDot({sev}: {sev: Sev}) {
  const t = useT();
  return <StatusDot variant={DOT[sev]} label={t(`web.sev.${sev}`)} />;
}

// The main fix of a row as one button; any other fixes sit in its "more" menu.
export function RemedyButtons({check, remedies}: {check: string; remedies: RemedyView[]}) {
  const t = useT();
  const busy = useStore(s => s.state?.busy ?? false);
  if (!remedies.length) return null;
  const [first, ...rest] = remedies;
  return (
    <HStack gap={1} vAlign="center">
      <Button
        label={first.label}
        size="sm"
        variant="primary"
        tooltip={first.cmd || undefined}
        isDisabled={busy && !INSTANT.has(first.kind)}
        clickAction={() => act('act', check, first.id)}
      />
      {rest.length > 0 && (
        <MoreMenu
          size="sm"
          label={t('web.more_fixes')}
          items={rest.map(r => ({label: r.label, onClick: () => void act('act', check, r.id)}))}
        />
      )}
    </HStack>
  );
}

export function PlanDialog() {
  const plan = useStore(s => s.plan);
  return plan ? <PlanBody key={plan.id} plan={plan} /> : null;
}

function PlanBody({plan}: {plan: Plan}) {
  const t = useT();
  const [typed, setTyped] = useState('');
  const [choice, setChoice] = useState(plan.choices[0] ?? '');
  const [error, setError] = useState('');
  const close = () => setStore({plan: null});
  const typeOk = plan.confirm !== 'type' || typed.trim().length > 0;

  const confirm = async () => {
    try {
      const reply = await call<ActionReply>('run_plan', plan.id, typed, choice || null);
      setStore({plan: null});
      await handle(reply);
      if (reply?.job) notice(t('web.started', {title: reply.job.title}));
    } catch (e) {
      setError(errText(e));
    }
  };

  return (
    <Dialog isOpen onOpenChange={open => !open && close()} width={600} purpose="form">
      <Layout
        height="auto"
        header={<DialogHeader title={plan.title} onOpenChange={open => !open && close()} />}
        content={
          <LayoutContent>
            <VStack gap={3}>
              {plan.note && <Text>{plan.note}</Text>}
              {plan.warnings.map(w => (
                <Banner key={w} status="warning" title={w} />
              ))}
              {plan.steps.length > 0 && (
                <VStack gap={2}>
                  <Text type="label">{t('web.plan_steps', {n: plan.steps.length})}</Text>
                  {plan.steps.map((step, i) => (
                    <VStack key={i} gap={1}>
                      <Text weight="medium">{`${i + 1}. ${step.label}`}</Text>
                      {step.cmd && <CodeBlock code={step.cmd} size="sm" isWrapped width="100%" />}
                    </VStack>
                  ))}
                </VStack>
              )}
              {plan.choices.length > 0 && (
                <RadioList label={plan.note || t('web.choose')} isLabelHidden={!!plan.note}
                  value={choice} onChange={setChoice}>
                  {plan.choices.map(c => (
                    <RadioListItem key={c} value={c} label={c} />
                  ))}
                </RadioList>
              )}
              {plan.confirm === 'type' && (
                <TextInput
                  label={t('web.type_word', {word: plan.confirm_word})}
                  value={typed}
                  onChange={setTyped}
                  onEnter={() => typeOk && void confirm()}
                  hasAutoFocus
                  autoComplete="off"
                />
              )}
              {plan.danger && plan.confirm !== 'type' && (
                <Banner status="warning" title={t('web.danger')} />
              )}
              {error && <Banner status="error" title={error} />}
            </VStack>
          </LayoutContent>
        }
        footer={
          <LayoutFooter>
            <HStack gap={2} hAlign="end">
              <Button label={t('pkg.cancel')} variant="ghost" onClick={close} />
              <Button
                label={plan.danger ? t('web.run_anyway') : t('web.run')}
                variant={plan.danger ? 'destructive' : 'primary'}
                isDisabled={!typeOk}
                clickAction={confirm}
              />
            </HStack>
          </LayoutFooter>
        }
      />
    </Dialog>
  );
}
