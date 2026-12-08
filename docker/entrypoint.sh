#!/bin/sh
# obf-re-rl verifier container entrypoint.
#
#   serve [args]        HTTP API (default, incl. /v1/session/red/{start,tool,submit}).
#                       Env: OBF_RE_RL_HOST/PORT, OBF_RE_RL_UDS (unix socket, works with --network none),
#                       OBF_RE_RL_TOKEN (optional shared secret, header X-Verifier-Token)
#   job --in F --out F  one-shot offline job (JSON or JSONL), no sockets
#   selftest [--quick]  end-to-end corpus + LLVM-18 passes + Red tool sandbox + adversarial selftest
#   corpus-verify       sha256 + known-answer check of the vendored real C corpus
#   tasks | health | sample [...]   CLI helpers
#   healthcheck         exit 0 if the running service answers /health
#   shell               debugging shell
set -eu

cmd="${1:-serve}"
[ "$#" -gt 0 ] && shift || true

case "$cmd" in
  serve)
    if [ -n "${OBF_RE_RL_UDS:-}" ]; then
      mkdir -p "$(dirname "$OBF_RE_RL_UDS")" 2>/dev/null || true
      umask 0000   # socket must be reachable by the host user that bind-mounts the directory
    fi
    exec python -m obf_re_rl.verifier.server serve "$@"
    ;;
  job)         exec python -m obf_re_rl.verifier.server job "$@" ;;
  tasks|health|sample) exec python -m obf_re_rl.verifier.server "$cmd" "$@" ;;
  selftest)    exec python -m obf_re_rl.verifier.selftest "$@" ;;
  corpus-verify) exec python -m obf_re_rl.corpus.fetch_corpus --verify ;;
  healthcheck)
    if [ -n "${OBF_RE_RL_UDS:-}" ]; then
      exec python - <<'PY'
import http.client, os, socket, sys
class C(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX); self.sock.settimeout(5); self.sock.connect(os.environ["OBF_RE_RL_UDS"])
c = C("localhost"); c.request("GET", "/health", headers={"X-Verifier-Token": os.environ.get("OBF_RE_RL_TOKEN", "")})
sys.exit(0 if c.getresponse().status == 200 else 1)
PY
    fi
    exec python - <<'PY'
import os, sys, urllib.request
req = urllib.request.Request("http://127.0.0.1:%s/health" % os.environ.get("OBF_RE_RL_PORT", "8787"),
                             headers={"X-Verifier-Token": os.environ.get("OBF_RE_RL_TOKEN", "")})
sys.exit(0 if urllib.request.urlopen(req, timeout=5).status == 200 else 1)
PY
    ;;
  shell|sh|bash) exec /bin/bash "$@" ;;
  *) exec "$cmd" "$@" ;;
esac
