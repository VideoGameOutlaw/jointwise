import { expect, test, type Page } from '@playwright/test';

const IDS = ['arm', 'route', 'walk', 'slam', 'swing', 'park'];
async function watch(page: Page): Promise<string[]> {
  const bad: string[] = [];
  page.on('pageerror', (e) => bad.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') bad.push(m.text()); });
  page.on('response', (r) => { if (r.status() >= 400) bad.push(`${r.status()} ${r.url()}`); });
  return bad;
}
for (const [w, h] of [[375, 740], [768, 1024], [1024, 768], [1440, 900]]) {
  test(`every plate fits ${w}px with no sideways overflow or clipped words`, async ({ page }) => {
    const bad = await watch(page);
    await page.setViewportSize({ width: w, height: h });
    for (const id of IDS) {
      await page.goto(`/#${id}`);
      await page.reload();
      await page.waitForTimeout(400);
      const o = await page.evaluate(() => ({
        sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth,
        clipped: [...document.querySelectorAll('button, dd, dt, li, label, h1')].filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => e.textContent),
        painted: (() => { const c = document.querySelector('canvas') as HTMLCanvasElement, d = (c.getContext('2d') as CanvasRenderingContext2D).getImageData(0, 0, c.width, c.height).data, s = new Set<number>(); for (let i = 0; i < d.length; i += 404) s.add((d[i] << 16) | (d[i + 1] << 8) | d[i + 2]); return s.size; })(),
      }));
      expect(o.sw, id).toBeLessThanOrEqual(o.cw);
      expect(o.clipped, id).toEqual([]);
      expect(o.painted, id).toBeGreaterThan(5);
      await page.screenshot({ path: `test-results/shots/${id}-${w}.png`, fullPage: true });
    }
    expect(bad).toEqual([]);
  });
}
test('tabs move with the keyboard and the arm answers arrow keys', async ({ page }) => {
  await page.goto('/');
  await page.locator('#tab-arm').focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('#tab-route')).toBeFocused();
  await expect(page.locator('#title')).toHaveText('Plan');
  await page.keyboard.press('Home');
  await page.locator('#view').focus();
  const before = await page.locator('#readouts').innerText();
  for (let i = 0; i < 12; i++) await page.keyboard.press('ArrowUp');
  await expect.poll(() => page.locator('#readouts').innerText()).not.toBe(before);
});
test('dragging the ring moves the target', async ({ page }) => {
  await page.goto('/');
  await page.waitForTimeout(300);
  const b = await page.locator('#view').boundingBox();
  if (!b) throw new Error('no canvas');
  const before = await page.locator('#readouts').innerText();
  // find the red ring by colour
  const at = await page.evaluate(() => { const c = document.querySelector('canvas') as HTMLCanvasElement, r = c.width / c.clientWidth, d = (c.getContext('2d') as CanvasRenderingContext2D).getImageData(0, 0, c.width, c.height).data; let x = 0, y = 0, n = 0; for (let j = 0; j < c.height; j += 2) for (let i = 0; i < c.width; i += 2) { const k = (j * c.width + i) * 4; if (d[k] > 190 && d[k + 1] < 90 && d[k + 2] < 70) { x += i; y += j; n++; } } return [x / n / r, y / n / r]; });
  await page.mouse.move(b.x + at[0] + 1, b.y + at[1] + 1);
  await page.mouse.down(); await page.mouse.move(b.x + at[0] - 120, b.y + at[1] + 60, { steps: 8 }); await page.mouse.up();
  await expect.poll(() => page.locator('#readouts').innerText()).not.toBe(before);
});
test('planning finds and proves a route', async ({ page }) => {
  await page.goto('/#route');
  await page.locator('#c-plan').click();
  await expect(page.locator('#readouts')).toContainText('route found', { timeout: 20000 });
  await expect(page.locator('#readouts')).toContainText('proved');
});
test('the cart-pole solves and balances', async ({ page }) => {
  await page.goto('/#swing');
  await page.locator('#c-solve').click();
  await expect(page.locator('#readouts')).toContainText('balanced', { timeout: 50000 });
});
