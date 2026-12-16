# Maths Studio Web App

Local-first guided mathematics study webapp deployed via GitHub Pages.

## Local Development

```bash
cd web
npm install
npm run dev
```

## Quality Checks

```bash
npm run lint
npm run typecheck
npm run test
npm run build
```

## Optional Dexie Cloud Sync

The app works 100% locally in IndexedDB out of the box (plus JSON export/import in **Progress**).

To enable multi-device sync via Dexie Cloud:
1. Create a Dexie Cloud database and whitelist your local origin (`http://localhost:5173`) and GitHub Pages origin (`https://<user>.github.io`).
2. For local dev, set `VITE_DEXIE_CLOUD_URL=https://<your-db>.dexie.cloud` in `web/.env.local`.
3. For GitHub Pages, add a repository Actions variable named `DEXIE_CLOUD_URL` (Settings → Secrets and variables → Actions → Variables) and set GitHub Pages Source to **GitHub Actions**.
