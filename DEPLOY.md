# Putting MonteCarlo Lab online

One small Linux server runs everything: the website, the API with its background jobs, and Caddy, which gets and renews the HTTPS certificate by itself.

**Before inviting others:** Alpaca's free market data is for your own use. Check Alpaca's and Yahoo's terms before showing their prices to other people. The app gives suggestions, not financial advice, and never places orders.

## What you need

- A server with Ubuntu 24.04, 4 GB of memory, 2 CPUs and 20 GB of disk, from any provider.
- A domain name (a subdomain is fine) with an A record pointing to the server's address.
- Ports 80 and 443 open to everyone, and 22 (SSH) open to you.
- Your Alpaca market-data keys.

## First start

On the server:

```
curl -fsSL https://get.docker.com | sh
git clone https://github.com/Prnv04/mc-lab.git && cd mc-lab
cp .env.example .env && chmod 600 .env
nano .env                      # fill in DOMAIN and the two Alpaca keys
docker compose up -d --build   # several minutes the first time
docker compose exec api python -m mclab.api.auth invite --admin
```

Open `https://your-domain`, choose "I have an invite code" and create your account with the code printed by the last command. Invite others from Settings.

The first start downloads two years of prices. A banner on the site says so, and forecasts appear as each stock becomes ready. Follow it with `docker compose logs -f api`.

## What runs by itself

| When | What |
|---|---|
| Every weekday, 18:30 New York | database backup, new prices, VIX, rates and option prices; the models are refitted from these for the next session |
| At every start | the same refresh, if any sessions are missing |
| During market hours | live prices, forecasts, advice, and a check that prices still arrive |
| After a crash or reboot | all three programs restart |

## Knowing when something is wrong

- Set `MCLAB_ALERT_URL` in `.env` to a Slack or Discord webhook, or an `https://ntfy.sh/your-secret-topic` address. You get a message when live prices stop for 5 minutes, a refresh fails, or the history falls behind.
- The app cannot report its own server being down. Point a free uptime monitor at `https://your-domain/api/health/deep`. It answers 200 when all is well, and 503 with the failing part named otherwise.
- Logs: `docker compose logs --tail 200 api`. They are rotated, so they cannot fill the disk.

## Backups

Accounts, saved holdings and the advice log are copied every weekday evening, and the last 14 copies are kept. They are on the same server, so also copy them elsewhere now and then:

```
docker compose cp api:/data/cache/backups ./backups
```

To restore one:

```
docker compose stop api
docker compose run --rm api python -m mclab.workers.restore              # lists the copies
docker compose run --rm api python -m mclab.workers.restore api-20261216-183000.sqlite
docker compose start api
```

The replaced database is kept next to the backups. Market data needs no backup, because it is downloaded again.

## Updating

```
git pull && docker compose up -d --build
```

Accounts and data are kept. Advisor sessions that are running stop and must be started again, so update outside market hours. Do not run `docker compose down -v`: the `-v` deletes the accounts and data.

## People

```
docker compose exec api python -m mclab.api.auth users
docker compose exec api python -m mclab.api.auth disable NAME
docker compose exec -it api python -m mclab.api.auth reset NAME     # asks for a new password
```

## Limits to know about

- One API process handles everyone: 24 advisor sessions at once, 6 per person, and 30 stocks with streamed prices. It is meant for a small invited group.
- Alpaca allows one live price connection per account, so do not run live mode at home with the same keys while the server is on.
- The S&P 500 list is a stored snapshot (`data/universe/`). Run `python -m mclab.data.download --what constituents` and commit the new file when the index changes.
