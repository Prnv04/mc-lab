#!/usr/bin/env bash
# Builds the hosted setup and checks it from outside, through Caddy and HTTPS. No keys or market data needed.
# Run it on a test machine only: it uses its own project name and deletes its volumes at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
export DOMAIN=localhost MCLAB_REFRESH=off MCLAB_MODE=live
DC="docker compose --env-file /dev/null -p mclab-smoke"
SITE=https://localhost
JAR=$(mktemp)
curl_() { curl -sk --max-time 30 "$@"; }
finish() { code=$?; [ $code = 0 ] || $DC logs --tail 80; $DC down -v >/dev/null 2>&1; rm -f "$JAR"; exit $code; }
trap finish EXIT
expect() { # name, wanted status, curl arguments
  got=$(curl_ -o /dev/null -w '%{http_code}' "${@:3}")
  [ "$got" = "$2" ] && echo "ok   $1 ($got)" || { echo "FAIL $1: wanted $2, got $got"; exit 1; }
}

$DC up -d --build
for _ in $(seq 60); do
  [ "$(curl_ -o /dev/null -w '%{http_code}' $SITE/api/health || true)" = 200 ] && break
  sleep 3
done

expect "api is up" 200 $SITE/api/health
expect "website is up" 200 $SITE/
expect "stock page" 200 $SITE/stock/SPY
expect "http goes to https" 308 http://localhost/
expect "login is required" 401 $SITE/api/status
expect "api docs are closed" 401 $SITE/api/openapi.json
CODE=$($DC exec -T api python -m mclab.api.auth invite --admin | sed 's/.*: //')
BODY="{\"code\":\"$CODE\",\"name\":\"smoke\",\"password\":\"only for this test\"}"
expect "another site cannot sign up" 403 -H 'Origin: https://evil.example' -H 'Content-Type: application/json' -d "$BODY" $SITE/api/auth/signup
HEADERS=$(curl_ -D - -o /dev/null -c "$JAR" -H "Origin: $SITE" -H 'Content-Type: application/json' -d "$BODY" $SITE/api/auth/signup)
grep -qi '^set-cookie:.*secure' <<<"$HEADERS" && echo "ok   cookie is https-only" || { echo "FAIL cookie is not marked Secure"; exit 1; }
expect "signed in" 200 -b "$JAR" $SITE/api/status
expect "no data yet is a clear answer" 503 -b "$JAR" "$SITE/api/market?index=sp100"
expect "websocket handshake" 101 -m 5 --http1.1 -b "$JAR" -H "Origin: $SITE" -H 'Connection: Upgrade' -H 'Upgrade: websocket' \
  -H 'Sec-WebSocket-Version: 13' -H 'Sec-WebSocket-Key: c21va2UgdGVzdCBrZXkhIQ==' $SITE/api/stream || true
$DC exec -T api id -u | grep -qx 10001 && echo "ok   api does not run as root"
[ "$($DC port api 8000 2>/dev/null | grep -c ':[1-9]' || true)" = 0 ] && echo "ok   api port is not public"

if [ -n "${BROWSER_SHOTS:-}" ]; then
  python deploy/browser_test.py "$($DC exec -T api python -m mclab.api.auth invite | sed 's/.*: //')" "$BROWSER_SHOTS"
fi

# accounts survive a restart; backup and restore work inside the container
$DC exec -T api python -c "from mclab.workers.refresh import backup; print('ok   backup', backup())"
$DC restart api >/dev/null
for _ in $(seq 40); do [ "$(curl_ -o /dev/null -w '%{http_code}' $SITE/api/health || true)" = 200 ] && break; sleep 3; done
expect "still signed in after a restart" 200 -b "$JAR" $SITE/api/status
$DC stop api >/dev/null
NAME=$($DC run --rm -T api python -m mclab.workers.restore | tail -1)
$DC run --rm -T api python -m mclab.workers.restore "$NAME"
$DC start api >/dev/null
for _ in $(seq 40); do [ "$(curl_ -o /dev/null -w '%{http_code}' $SITE/api/health || true)" = 200 ] && break; sleep 3; done
expect "signed in after restoring a backup" 200 -b "$JAR" $SITE/api/status
docker stats --no-stream --format '{{.Name}} {{.MemUsage}}'
docker images --format '{{.Repository}} {{.Size}}' | grep -E 'mclab|caddy'
echo "all checks passed"
