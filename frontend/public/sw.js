// Offline shell for the installed app. API / WebSocket / .ply traffic to the PC is never cached.
const CACHE = 'airdrop-v1';
const SHELL = ['./', './index.html', './manifest.webmanifest', './icons/icon-192.png', './icons/icon-512.png'];

self.addEventListener('install', (e) => {
  self.skipWaiting();
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).catch(() => undefined));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

function store(req, res) {
  if (res && res.ok) {
    const copy = res.clone();
    caches.open(CACHE).then((c) => c.put(req, copy));
  }
  return res;
}

self.addEventListener('fetch', (e) => {
  const req = e.request;
  const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin) return;
  if (/\/(api|ws|outputs)\//.test(url.pathname)) return;
  if (req.mode === 'navigate') {
    // Network first so updates show up; cached page when offline.
    e.respondWith(fetch(req).then((r) => store(req, r)).catch(() => caches.match(req).then((r) => r || caches.match('./index.html'))));
    return;
  }
  // Hashed assets, MediaPipe wasm and the hand model: cache first.
  e.respondWith(caches.match(req).then((hit) => hit || fetch(req).then((r) => store(req, r))));
});
