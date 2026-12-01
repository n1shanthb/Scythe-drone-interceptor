# Live 3D Drone Intercept Frontend

React Three Fiber tactical simulator. Talks to the Python API on `:8000`.

## Run

```powershell
# Terminal 1 — API (E: venv)
E:\Drone intercept\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000

# Terminal 2 — UI (npm cache on E:)
$env:npm_config_cache = "E:\npm-cache"
cd "E:\Drone intercept\frontend"
npm run dev
```

Open http://127.0.0.1:5173
