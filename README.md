# Sculptures in AR

Each sculpture has its own page and QR code:

- `/` gallery of all pieces
- `/tara` Tara (animated leaves, opens at 4x life size in AR, pinch to resize)
- `/lady-tara` redirects to `/tara` so earlier QR codes keep working

Models live in `models/` (`.glb` for Android/web, `.usdz` for iPhone); poster images in `posters/`.
Hosted on Vercel: every push to `main` goes live automatically.
