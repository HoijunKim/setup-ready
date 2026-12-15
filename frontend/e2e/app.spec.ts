import {expect, test, type Page} from '@playwright/test';

const open = async (page: Page, lang: 'ko' | 'en') => {
  await page.goto(`/index.html?mock=1&lang=${lang}`);
  await expect(page.getByRole('heading', {level: 1})).toBeVisible();
};

test('the overview shows the verdict, presets and checks in Korean', async ({page}) => {
  await open(page, 'ko');
  await expect(page.getByText('사용 가능, 경고 있음')).toBeVisible();
  await expect(page.getByRole('heading', {name: '용도별 준비 상태'})).toBeVisible();
  await expect(page.getByRole('heading', {name: 'PyTorch', exact: true})).toBeVisible();
  await expect(page.getByRole('heading', {name: '점검 항목'})).toBeVisible();
  await expect(page.locator('body')).not.toContainText(/\bweb\.[a-z_.]+/);   // no raw string keys
});

test('fix everything shows the exact commands before anything runs', async ({page}) => {
  await open(page, 'en');
  await page.getByRole('button', {name: 'Fix everything'}).click();
  const dialog = page.getByRole('dialog');
  await expect(dialog).toContainText('pip install');
  await dialog.getByRole('button', {name: 'Cancel'}).click();
  await expect(dialog).toBeHidden();
});

test('the command palette moves between pages', async ({page}) => {
  await open(page, 'en');
  await page.keyboard.press('Control+k');
  const search = page.getByPlaceholder('Type a command or page');
  await search.fill('Packages');
  await expect(page.getByRole('option').first()).toContainText('Go to: Packages');   // narrowed
  await search.press('Enter');
  await expect(page.getByRole('heading', {level: 1})).toHaveText('Packages');
  await expect(page.getByText('Common packages')).toBeVisible();
});

test('the environments page lists the environments', async ({page}) => {
  await open(page, 'en');
  await page.keyboard.press('Control+3');
  await expect(page.getByRole('heading', {level: 1})).toHaveText('Environments');
  await expect(page.getByRole('main').getByText('ml-env-1', {exact: true})).toBeVisible();
  await expect(page.getByRole('button', {name: 'Create environment'})).toBeVisible();
});

test('the theme follows the system in auto mode', async ({page}) => {
  await page.emulateMedia({colorScheme: 'dark'});
  await open(page, 'en');
  const bg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  const [r, g, b] = bg.match(/\d+/g)!.map(Number);
  expect(r + g + b).toBeLessThan(150);
});
