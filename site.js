// Theme uses the system default until a reader chooses an appearance.
const themeButton = document.querySelector('.theme');
const systemTheme = matchMedia('(prefers-color-scheme: dark)');
function currentTheme() {
  return document.documentElement.dataset.theme || (systemTheme.matches ? 'dark' : 'light');
}
function setThemeLabel() {
  const label = 'Switch to ' + (currentTheme() === 'dark' ? 'light' : 'dark') + ' theme';
  themeButton.setAttribute('aria-label', label);
  themeButton.title = label;
}
themeButton.addEventListener('click', () => {
  const theme = currentTheme() === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem('retopk-theme', theme); } catch { /* The current page still changes. */ }
  setThemeLabel();
});
systemTheme.addEventListener('change', setThemeLabel);
setThemeLabel();

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const timingPanel = document.querySelector('.attention-profile');
const contextButtons = [...timingPanel.querySelectorAll('[data-context]')];
const timeRows = [...timingPanel.querySelectorAll('[data-time-row]')];
const replayTiming = document.querySelector('#replay-timing');
const slowMotionFactor = 250;
const axisMaxMs = 9;
let sweeps = [];

function stopSweeps() {
  for (const sweep of sweeps) sweep.cancel();
  sweeps = [];
}
function animateTiming() {
  stopSweeps();
  if (reducedMotion.matches) return;
  for (const row of timeRows) {
    const bar = row.querySelector('.time-fill');
    // Reveal an already scaled bar at a common number of pixels per measured ms.
    const duration = Number(row.dataset.totalMs) * slowMotionFactor;
    sweeps.push(bar.animate([{clipPath:'inset(0 100% 0 0)'}, {clipPath:'inset(0 0% 0 0)'}],
      {duration, easing:'linear'}));
  }
}
function showTiming(button, animate) {
  stopSweeps();
  for (const candidate of contextButtons) candidate.setAttribute('aria-pressed', String(candidate === button));
  const data = button.dataset;
  for (const row of timeRows) {
    const prefix = row.dataset.timeRow === 'Exact' ? 'exact' : 'reuse';
    const total = Number(data[prefix+'Ms']);
    const fullHistory = Number(data[prefix+'History']);
    const bar = row.querySelector('.time-fill');
    row.dataset.totalMs = String(total);
    bar.style.width = (100 * total / axisMaxMs) + '%';
    bar.style.setProperty('--history', (100 * fullHistory / total) + '%');
    row.querySelector('output').textContent = total.toFixed(2) + ' ms';
    row.title = 'Full-history scoring and selection: ' + fullHistory.toFixed(2) +
      ' ms. Other attention work: ' + (total-fullHistory).toFixed(2) + ' ms.';
  }
  document.querySelector('#profile-speed').textContent = (data.exactMs/data.reuseMs).toFixed(2)+'×';
  document.querySelector('#profile-insight').textContent = 'At '+data.context+
    'K, full-history scoring and selection fall from '+Number(data.exactHistory).toFixed(2)+
    ' to '+Number(data.reuseHistory).toFixed(2)+' ms/token.';
  if (animate) animateTiming();
}
for (const button of contextButtons) button.addEventListener('click', () => showTiming(button,true));
replayTiming.addEventListener('click', animateTiming);
reducedMotion.addEventListener('change', () => {if (reducedMotion.matches) stopSweeps();});
showTiming(contextButtons.find(button => button.getAttribute('aria-pressed') === 'true'),false);
if ('IntersectionObserver' in window && !reducedMotion.matches) {
  const once = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) {once.disconnect(); animateTiming();}
  },{threshold:0.65});
  once.observe(timingPanel);
}

const metrics = document.querySelectorAll('[data-metric]');
function showMetric(key) {
  metrics.forEach(button => {
    const active = key === button.dataset.metric;
    button.setAttribute('aria-pressed', String(active));
    document.getElementById(button.getAttribute('aria-controls')).hidden = !active;
  });
}
metrics.forEach(button => button.addEventListener('click', () => showMetric(button.dataset.metric)));
showMetric('speed');

const dialog = document.querySelector('#lightbox');
document.querySelectorAll('.enlarge').forEach(link => link.addEventListener('click', event => {
  if (!dialog.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  const figure = link.closest('figure');
  const image = dialog.querySelector('img');
  image.src = link.href;
  image.alt = figure.querySelector('img').alt;
  dialog.querySelector('h3').textContent = figure.querySelector('b').textContent;
  dialog.showModal();
}));
document.querySelector('#close-lightbox').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => {if (event.target === dialog) dialog.close();});

const navItems = [...document.querySelectorAll('.navlinks a')];
const sections = navItems.map(link => document.querySelector(link.hash));
function updateNav() {
  const boundary = document.querySelector('.site-nav').offsetHeight + 32;
  let index = -1;
  sections.forEach((section, i) => {if (section.getBoundingClientRect().top <= boundary) index=i;});
  if (innerHeight + scrollY >= document.documentElement.scrollHeight-2) index=sections.length-1;
  navItems.forEach((link,i) => {
    if (i === index) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  });
}
addEventListener('scroll',updateNav,{passive:true});
addEventListener('resize',updateNav);
updateNav();

const copyButton = document.querySelector('#copy');
copyButton.addEventListener('click', async () => {
  const citation = document.querySelector('#bibtex');
  let copied = false;
  try {await navigator.clipboard.writeText(citation.textContent); copied=true;}
  catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = getSelection();
    selection.removeAllRanges(); selection.addRange(range);
    try {copied=document.execCommand('copy');} catch { /* The reader can copy the selection. */ }
    if (copied) selection.removeAllRanges();
  }
  copyButton.textContent = copied ? 'Copied' : 'Citation selected';
  document.querySelector('#copy-status').textContent = copied ? 'Citation copied.' : 'Use your copy shortcut to copy the selected citation.';
});
