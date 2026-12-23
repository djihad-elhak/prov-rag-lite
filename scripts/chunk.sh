#!/usr/bin/env bash
# Run a resumable stage for at most N seconds (default 560), so long CPU jobs can run in
# bounded foreground chunks. Prints free RAM first. Usage: bash scripts/chunk.sh <seconds> <cmd...>
secs=$1; shift
echo "free MB: $(powershell -command '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)')"
timeout "$secs" "$@"
code=$?
[ $code -eq 124 ] && echo "chunk ended (time budget)" || echo "exit=$code"
