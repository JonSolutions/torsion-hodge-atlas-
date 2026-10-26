#!/bin/sh
set -u
mkdir -p /logs/verifier
chmod 700 /logs/verifier
printf '0\n' > /logs/verifier/reward.txt

# Always leave the reward directory and its files host-readable, no matter how
# this script exits, so the harness can collect the reward after the container
# stops.
relax() {
  chmod 755 /logs/verifier 2>/dev/null || true
  chmod 644 /logs/verifier/reward.txt /logs/verifier/ctrf.json 2>/dev/null || true
}
trap relax EXIT

cd /tests
if pytest -q --ctrf /logs/verifier/ctrf.json; then
  printf '1\n' > /logs/verifier/reward.txt
else
  printf '0\n' > /logs/verifier/reward.txt
fi
exit 0
