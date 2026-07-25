#!/bin/sh
# Applies database migrations before the app starts serving.
#
# Running this in the entrypoint rather than in application code means a
# rolling ECS deploy migrates once per task start, and a task that cannot
# reach the database fails fast instead of serving 500s.
set -e

if [ "${RUN_MIGRATIONS:-1}" = "1" ]; then
  echo "entrypoint: applying database migrations"
  alembic upgrade head
fi

exec "$@"
