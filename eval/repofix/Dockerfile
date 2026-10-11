# Sandbox image for repository-repair tasks.
#
# The agent's sandbox runs with --network none, so everything a repository's
# test suite imports must already be present here. The repositories used by
# eval/repofix/setup.sh are pure Python and need nothing beyond pytest; add to
# this list rather than expecting pip to run inside the sandbox.
FROM python:3.12-slim

RUN pip install --no-cache-dir pytest==8.3.4 pytest-timeout==2.3.1

# Repositories are mounted at /work. Adding src/ covers src-layout packages,
# which are otherwise unimportable without an install step the sandbox cannot
# perform. The per-repository commands in setup.sh set this as well, so the
# local sandbox behaves identically.
WORKDIR /work
ENV PYTHONPATH=/work/src:/work \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
