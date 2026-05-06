/**
 * Render DG-RRT* maps to high-res PNG via Edge + Puppeteer.
 * Uses render_maps.html canvas output, captures each at hi-res.
 */
const puppeteer = require('puppeteer-core');
const path = require('path');
const fs = require('fs');

const HTML_FILE = `file:///${path.join(__dirname, 'render_maps.html').replace(/\\/g, '/')}`;
const OUTPUT_DIR = __dirname;
const EDGE_PATH = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const MAP_NAMES = ['narrow_passage', 'maze', 'extreme_narrow'];

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function main() {
  console.log('Launching Edge (headless)...');
  const browser = await puppeteer.launch({
    executablePath: EDGE_PATH,
    headless: true,
    args: ['--no-sandbox', '--disable-gpu', '--disable-software-rasterizer'],
  });

  const page = await browser.newPage();

  // Render at high deviceScaleFactor for crisp output
  await page.setViewport({ width: 800, height: 800, deviceScaleFactor: 6 });

  console.log(`Loading: ${HTML_FILE}`);
  await page.goto(HTML_FILE, { waitUntil: 'networkidle0' });
  await sleep(1500); // let JS finish drawing canvases

  // Verify canvases exist
  const canvasCount = await page.$$eval('canvas', els => els.length);
  console.log(`Found ${canvasCount} canvases`);

  for (let i = 0; i < Math.min(canvasCount, MAP_NAMES.length); i++) {
    const name = MAP_NAMES[i];
    const pngPath = path.join(OUTPUT_DIR, `${name}_map.png`);

    // Screenshot just this canvas element
    const canvasEl = await page.$$('canvas');
    await canvasEl[i].screenshot({ path: pngPath, type: 'png', omitBackground: false });

    const kb = (fs.statSync(pngPath).size / 1024).toFixed(0);
    console.log(`  ${name}_map.png  (${kb} KB)`);
  }

  await browser.close();
  console.log('Done!');
}

main().catch(e => { console.error(e); process.exit(1); });
