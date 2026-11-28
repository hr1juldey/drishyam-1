#!/usr/bin/env bash
# Night C status board — self-serve monitoring (run: bash scripts/night_c_status.sh)
R=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$R"
ts_line() { tail -1 "$1" 2>/dev/null | cut -c1-100; }
echo "=== NIGHT C STATUS ($(date '+%H:%M:%S')) ==="
echo "[1] TS-POLISH (CPU)   : $(grep -c 'WROTE artifacts' artifacts/ts_polish_v5a_cpu.log 2>/dev/null | sed 's/1/DONE/;s/0/running/') | last: $(ts_line artifacts/ts_polish_v5a_cpu.log)"
grep -E '^(noul|choice|score|OVERALL)' artifacts/ts_polish_v5a_cpu.log 2>/dev/null | tail -4 | sed 's/^/    /'
TP=$(pgrep -f '/.*python -m drishyam.ts_polish' | head -1)
[ -n "$TP" ] && echo "    proc: ALIVE pid=$TP cpu=$(ps -o pcpu= -p "$TP" | tr -d ' ')%" || echo "    proc: exited"
echo "[2] CORD v2 download  : $(du -sh runs/hub_ref/cord 2>/dev/null | cut -f1) | $(grep -o 'CORD_DL_EXIT=[0-9]*' runs/hub_ref/cord/download.log 2>/dev/null || echo 'downloading')"
echo "[3] FindIt download   : $(du -sh runs/hub_ref/findit 2>/dev/null | cut -f1) | $(grep -o 'FINDIT_DL_EXIT=[0-9]*' runs/hub_ref/findit/download.log 2>/dev/null || echo 'downloading')"
echo "[4] Artifacts so far  : $(ls artifacts/ts_polish_v5a.json 2>/dev/null || echo 'ts verdict pending') | cord-zero: $(ls artifacts/cord_table_zs.json 2>/dev/null || echo 'pending') | findit-zs: $(ls artifacts/findit_table_zs.json 2>/dev/null || echo 'pending')"
echo "[5] GPU (user's)      : $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null)"
echo "[6] CPU load          : $(uptime | grep -oE 'load average.*')"
