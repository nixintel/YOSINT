#!/bin/sh
set -e
python manage.py migrate --noinput
python manage.py ensure_admin
exec gunicorn config.wsgi:application \
  --bind 0.0.0.0:8000 \
  --workers "${WEB_WORKERS:-3}" \
  --timeout "${WEB_TIMEOUT:-600}" \
  --access-logfile -
