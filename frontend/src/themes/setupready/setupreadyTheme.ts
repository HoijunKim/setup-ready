// setup-ready theme: Astryx neutral with an emerald accent (the brand colour of the app icon)
// and Pretendard, which covers Hangul and Latin with one variable font.
import {defineTheme} from '@astryxdesign/core/theme';
import {neutralTheme} from '@astryxdesign/theme-neutral';

const FALLBACKS =
  '-apple-system, BlinkMacSystemFont, "Segoe UI", "Malgun Gothic", "Apple SD Gothic Neo", Roboto, sans-serif';

export const colorModes = ['light', 'dark'] as const;

export const setupreadyTheme = defineTheme({
  name: 'setupready',
  extends: neutralTheme,
  typography: {
    body: {family: 'Pretendard Variable', fallbacks: FALLBACKS},
    heading: {family: 'Pretendard Variable', fallbacks: FALLBACKS},
  },
  tokens: {
    '--color-accent': ['#047857', '#34D399'],
    '--color-accent-muted': ['#D1FAE5', '#064E3B'],
    '--color-text-accent': ['#047857', '#6EE7B7'],
    '--color-icon-accent': ['#047857', '#6EE7B7'],
    '--color-on-accent': ['#FFFFFF', '#052E22'],
  },
});
