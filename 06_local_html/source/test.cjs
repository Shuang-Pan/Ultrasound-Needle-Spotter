// Run after npm ci with Chrome installed.
const { chromium } = require('playwright-core');
const { readdirSync } = require('node:fs');
const { resolve } = require('node:path');
const { pathToFileURL } = require('node:url');
const assert = require('node:assert/strict');

(async () => {
  const browser = await chromium.launch({channel: 'chrome', headless: true});
  try {
    const page = await browser.newPage({offline: true});
    const dir = resolve(__dirname, '../../02_data/examples');
    const examples = readdirSync(dir).filter(f => f.endsWith('.zip'));
    assert.equal(examples.length, 4);
    for (const file of examples) {
      await page.goto(pathToFileURL(resolve(__dirname, '../ultrasound_needle_tracking.html')).href);
      await page.waitForFunction(() => !document.querySelector('#status').innerText.includes('Initializing'));
      await page.setInputFiles('#file', resolve(dir, file));
      await page.waitForSelector('#csv:visible', {timeout: 120000});
      const csv = await page.evaluate(async () => (await fetch(document.querySelector('#csv').href)).text());
      const count = csv.trim().split('\n').length - 1;
      assert(count > 9);
      await page.waitForSelector('#save:visible');
      console.log(file, count, 'CSV rows, video ready');
      await page.goto('about:blank');
    }
  } finally {
    await browser.close();
  }
})();
