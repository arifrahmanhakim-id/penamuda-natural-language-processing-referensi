import asyncio, subprocess, sys, time, httpx, numpy as np
from data_smsa import uji

URL = "http://127.0.0.1:8017"
async def beban(klien, total):
    """Setiap klien mengirim permintaan berikutnya setelah jawabannya tiba."""
    L, antre = [], iter(range(total))
    async with httpx.AsyncClient(timeout=30) as c:
        async def kerja():
            for i in antre:
                t = time.perf_counter()
                r = await c.post(URL + "/sentimen",
                                 json={"teks": uji.teks[i % 1260]})
                assert r.status_code == 200
                L.append((time.perf_counter() - t) * 1e3)
        t0 = time.perf_counter()
        await asyncio.gather(*[kerja() for _ in range(klien)])
        lama = time.perf_counter() - t0
    p = np.percentile(L, [50, 95, 99])
    print(f"klien={klien:>2}  laju={total/lama:6.0f}/dtk  "
          f"p50={p[0]:.1f} p95={p[1]:.1f} p99={p[2]:.1f} md  "
          f"L={total/lama*np.mean(L)/1e3:.1f}", flush=True)

srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "layanan:app", "--port", "8017",
                        "--log-level", "warning"])
try:
    for _ in range(60):                       # tunggu sampai layanan sehat
        try:
            if httpx.get(URL + "/sehat").status_code == 200: break
        except httpx.ConnectError: time.sleep(0.5)
    asyncio.run(beban(1, 100))                # pemanasan
    for k in (1, 2, 4, 8, 16, 32): asyncio.run(beban(k, 800))
finally:
    srv.terminate(); srv.wait()
